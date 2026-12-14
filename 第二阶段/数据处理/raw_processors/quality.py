# Computational helpers migrated from the local archive; historical CLI omitted.
"""第二阶段数据处理模块的质量标记环节（第 3 天第 3 步）。保留原 22 列及全部原位置，追加时长、观看比、时间、重复线索和日表长度核查字段。"""
from __future__ import annotations
import csv
import hashlib
import io
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, localcontext, MAX_EMAX, MIN_EMIN
from pathlib import Path

BEIJING = timezone(timedelta(hours=8))
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
NULL_TOKENS = {'', 'na', 'n/a', 'nan', 'null', 'none', '<na>'}
SOURCE_COLUMNS = ['user_id','video_id','play_duration','video_duration','time','date','timestamp','watch_ratio','source_id','data_row_1based','user_id_normalized','user_id_status','video_id_normalized','video_id_status','timestamp_exact','timestamp_status','timestamp_window','identity_time_valid','user_hash_bucket','fixed_user_group','target_partition','target_assignment_status']
ADDED_COLUMNS = ['play_duration_quality_status','play_duration_usable','video_duration_quality_status','video_duration_usable','watch_ratio_quality_status','watch_ratio_usable','time_quality_status','date_quality_status','time_timestamp_relation','date_time_relation','duration_recomputed_ratio','watch_ratio_recomputed_abs_difference','watch_ratio_recomputed_relation','full_duplicate_candidate_count','full_duplicate_candidate_first_data_row','user_video_time_candidate_count','user_video_time_candidate_first_data_row','user_time_candidate_count','user_time_candidate_first_data_row','cross_date_other_fields_count','cross_date_other_fields_date_variants','cross_date_other_fields_first_data_row','daily_length_status','daily_content_length_ms','main_daily_length_relation','quality_review_reasons','quality_impact_codes','feedback_visibility_status','session_linkage_status','quality_record_disposition']
MAPPING_COLUMNS = ['removed_source_id','removed_data_row_1based','retained_source_id','retained_data_row_1based','evidence_ref','reason']
OUTPUT_NAMES = {'main':'主交互_质量处理完整记录.csv','confirmed_duplicate_mapping':'确认重复存储对应关系.csv','schema':'质量字段说明.json'}
REASON_DEFINITIONS = {
 'PD_UNUSABLE':('播放时长缺失或不满足有限非负规则。',['PLAY_FEATURES','DURATION_RATIO']),
 'VD_UNUSABLE':('主表逐条长度缺失或不满足有限严格正数规则。',['DURATION_RATIO']),
 'WR_UNUSABLE':('原始观看比缺失或不满足有限非负规则。',['WATCH_FEEDBACK']),
 'TIME_UNUSABLE':('time缺失或无法解析。',['TIME_ALIGNMENT']),
 'DATE_UNUSABLE':('date缺失或无法按YYYYMMDD解析。',['DATE_CHECKS']),
 'TS_UNUSABLE':('timestamp缺失、无法解析或非有限。',['TIME_ALIGNMENT','EVENT_ORDER']),
 'TIME_TS_DIFF':('time与timestamp按北京时间解释后不同，待核实。',['TIME_ALIGNMENT']),
 'DATE_TIME_DIFF':('date与time日历日期不同，业务关系待核实。',['DATE_CHECKS']),
 'DUP_ALL8':('原始8字段相同，仅为重复存储线索。',['EVENT_IDENTITY']),
 'DUP_UVT':('同规范用户、视频及精确timestamp，仅为重复线索。',['EVENT_IDENTITY']),
 'SAME_USER_TIME':('同用户同timestamp先后未知，不互作历史。',['EVENT_ORDER']),
 'CROSS_DATE_FIELDS':('除date外原始字段相同且date不同，仅为线索。',['EVENT_IDENTITY','DATE_CHECKS']),
 'DAILY_LENGTH_UNAVAILABLE':('日表该视频没有有效正长度或未覆盖。',['DAILY_CONTENT_LENGTH']),
 'DAILY_LENGTH_CONFLICT':('日表同视频有多个有效正长度，不任取一个。',['DAILY_CONTENT_LENGTH','LENGTH_SOURCE_CHECK']),
 'MAIN_DAILY_LENGTH_DIFF':('主表逐条长度与日表内容长度不同，仅作来源诊断。',['LENGTH_SOURCE_CHECK']),
 'WATCH_RATIO_RECOMPUTE_DIFF':('原始观看比与时长比不精确相等，仅作数值诊断。',['RATIO_CHECK']),
 'PD_OBSERVED_MAX':('等于上轮已登记最大播放量999639毫秒的个案，原因待核实；不是删除上限。',['EXTREME_CASE_REVIEW']),
 'WR_OBSERVED_MAX':('等于上轮已登记最大原始观看比573.4571428571429的个案，原因待核实；不是删除上限。',['EXTREME_CASE_REVIEW']),
}
IMPACT_DEFINITIONS = {
 'PLAY_FEATURES':'依赖播放量的用途缺条件，不清空独立有效的原始watch_ratio。',
 'DURATION_RATIO':'时长比及依赖两时长的达到长度指示等用途缺条件，不清空有效原始watch_ratio。',
 'WATCH_FEEDBACK':'需要该原始反馈的训练用途缺条件；不能直接删除原评价目标或改变原分母。',
 'TIME_ALIGNMENT':'相应时间核对或使用需核实，原timestamp/time/date不自动替换。',
 'DATE_CHECKS':'日期解析或业务含义需核实，不能自动作为统一日表连接或上传日判断依据。',
 'EVENT_IDENTITY':'事件身份待核实；候选组不是已证明重复存储，不去重。',
 'EVENT_ORDER':'先后或反馈可知性未确认；不凭行号强排，不跨异常重拼会话。',
 'DAILY_CONTENT_LENGTH':'日表内容长度用途缺条件；不清空主表有效反馈或仅据此排除交互。',
 'LENGTH_SOURCE_CHECK':'保留两个来源，来源差异不自动使整条交互不可用。',
 'RATIO_CHECK':'只登记差异，不覆盖、不截断、不按差异自动剔除原watch_ratio。',
 'EXTREME_CASE_REVIEW':'仅核查已观察极值个案，不预设任意上限或自动判无效。',
}

def require(condition, message):
 """检查条件 condition，成立时返回 None，失败时以 message 为错误说明抛出 ValueError。"""
 if not condition: raise ValueError(message)

def missing(text):
 """检查文本 text 去除首尾空白并折叠大小写后是否属于约定的缺失标记，返回布尔值。"""
 return text.strip().casefold() in NULL_TOKENS

def normalize_id(text):
 """从文本 text 返回去前导零的非负 ASCII 整数 ID（零保留为 '0'），格式不符时返回 None。"""
 return (text.lstrip('0') or '0') if re.fullmatch(r'[0-9]+',text) is not None else None

def numeric(text, *, positive=False):
 """解析数值字段文本 text，返回 Decimal 值与质量状态。positive 为真时零也标为无效，有限负数和无效零保留原数值，缺失、不可解析或非有限时数值为 None。"""
 if missing(text): return None,'missing'
 try: value=Decimal(text.strip())
 except (InvalidOperation,ValueError): return None,'unparseable'
 if not value.is_finite(): return None,'nonfinite'
 if value<0: return value,'negative'
 if positive and value==0: return value,'invalid_zero'
 return value,'valid'

def finite_timestamp(text):
 """解析时间戳文本 text，返回有限 Decimal 秒数，缺失、解析失败或非有限时返回 None。"""
 if missing(text): return None
 try: value=Decimal(text.strip())
 except (InvalidOperation,ValueError): return None
 return value if value.is_finite() else None

def parse_time(text):
 """解析 ISO 格式时间文本 text，无时区时按北京时间解释，有时区时转为北京时间。返回带时区的 datetime 和状态，缺失或不可解析时值为 None。"""
 if missing(text): return None,'missing'
 try:
  value=datetime.fromisoformat(text.strip())
  return (value.replace(tzinfo=BEIJING) if value.tzinfo is None else value.astimezone(BEIJING)),'valid'
 except (ValueError,OverflowError): return None,'unparseable'

def parse_date(text):
 """将文本 text 按八位 YYYYMMDD 解析，返回日历日期及状态，缺失或日期无效时值为 None。"""
 if missing(text): return None,'missing'
 if re.fullmatch(r'[0-9]{8}',text) is None: return None,'unparseable'
 try: return datetime.strptime(text,'%Y%m%d').date(),'valid'
 except ValueError: return None,'unparseable'

def time_seconds(value):
 """将带时区的日期时间 value 转为自 Unix 纪元起的 Decimal 秒数，保留微秒部分。"""
 delta=value.astimezone(timezone.utc)-EPOCH
 return Decimal(delta.days*86400+delta.seconds)+Decimal(delta.microseconds)/Decimal(1000000)

def signature(stat):
 """从文件状态 stat 提取设备号、inode、字节数及纳秒修改时间，按此顺序返回元组以核对文件是否变化。"""
 return stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns

class HashingRaw(io.RawIOBase):
 """包装二进制输入流，在读取数据的同时累计已读字节数和 SHA-256 摘要。"""
 def __init__(self,raw):
  """以可读二进制流 raw 初始化读取器，将摘要和已读字节数置为初始状态，返回 None。"""
  self.raw,self.digest,self.byte_count=raw,hashlib.sha256(),0
 def readable(self):
  """返回 True，表示该包装流支持读取。"""
  return True
 def readinto(self,target):
  """从底层流向可写缓冲区 target 读取数据，更新实际已读字节的摘要与计数，返回底层流报告的读取长度。"""
  size=self.raw.readinto(target)
  if size: self.digest.update(memoryview(target)[:size]);self.byte_count+=size
  return size

class HashingTextWriter:
 """将文本编码后写入二进制流，同时记录写入字节的 SHA-256 摘要和总数。"""
 def __init__(self,raw):
  """以可写二进制流 raw 初始化写入器，将摘要和写入字节数置为初始状态，返回 None。"""
  self.raw,self.digest,self.byte_count=raw,hashlib.sha256(),0
 def write(self,text):
  """将字符串 text 编为 UTF-8 并完整写入底层流，更新字节摘要和计数，返回写入的字符数。"""
  value=text.encode('utf-8')
  if self.raw.write(value)!=len(value): raise OSError('Incomplete CSV output write')
  self.digest.update(value);self.byte_count+=len(value)
  return len(text)

def fingerprint(path):
 """计算 path 指定文件的 SHA-256 并核对读取前后状态，返回绝对路径、摘要、字节数和纳秒修改时间。"""
 path=Path(path).resolve();before=path.stat()
 with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
 after=path.stat();require(signature(before)==signature(after),f'File changed during hashing: {path}')
 return {'path':str(path),'sha256':digest,'size_bytes':before.st_size,'mtime_ns':str(before.st_mtime_ns)}

def write_json(path,value):
 """将可序列化的 value 写入 path 指定的新 UTF-8 JSON 文件，成功时返回 None。"""
 with Path(path).open('x',encoding='utf-8',newline='\n') as stream:
  json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n')

def schema_document():
 """返回质量标记字段的说明字典，包含原列和新增列、状态值、判定规则、原因代码及其影响范围。"""
 return {
  'source_columns_unchanged':SOURCE_COLUMNS,'added_columns':ADDED_COLUMNS,
  'numeric_status':{'valid':'符合该字段自身数值规则，不代表推荐时已知或整行可用。','missing':'既定空白/NA类缺失，含NaN文本。','unparseable':'不能解析的非缺失数值。','nonfinite':'非有限值。','negative':'负值。','invalid_zero':'仅视频长度0不满足严格为正。'},
  'numeric_usable':'1/0只表示自身数值规则有效性；零播放、零观看比及watch_ratio>1均可有效，不代表历史可知。',
  'time_date_status':['valid','missing','unparseable'],
  'time_timestamp_relation':['consistent','different','not_comparable'],
  'date_time_relation':['same_calendar_date','different_calendar_date','not_comparable'],
  'watch_ratio_recomputed_relation':['exact_equal','different','not_computable','original_unusable'],
  'ratio_rule':'p有限非负、v有限且正时以原毫秒值算p/v，Decimal精度80；wr有效才比较，精确相等用wr*v==p。原wr不覆盖、不截断。',
  'duplicate_fields':'计数含本行，full/uvt/ut>1才是候选。cross仅date_variants>1才是跨日期候选。first_data_row仅为候选组第一原位置，不表示去重保留记录；uvt/ut键无效时count=0/first为空。',
  'daily_length_status':['video_absent','no_valid_positive_length','valid_unique','conflicting_valid_lengths'],
  'main_daily_length_relation':['main_unusable','daily_unavailable','same','different','conflicting_daily_lengths'],
  'daily_lookup':'按video_id归集日表全观察期有效长度集合，每条主交互只诊断一次，不扩行，不据此证明历史可见；只有唯一有效长度时填daily_content_length_ms，不覆盖主表逐条长度。',
  'reason_codes':{code:{'meaning':meaning,'impact_codes':impacts,'whole_record_unusable_automatically':False} for code,(meaning,impacts) in REASON_DEFINITIONS.items()},
  'impact_codes':IMPACT_DEFINITIONS,'reason_separator':'|',
  'record_disposition':{'retained_pending_verification':'命中字段问题或待核实线索，整行仍保留。','retained_field_checks_only':'本步未命中上述理由，但未判定历史、目标及会话整体资格。'},
  'feedback_visibility_status':'固定not_assessed，未逐条确认反馈可知性。',
  'session_linkage_status':'固定not_assessed；中间原位置全部保留，不跨异常重拼会话。',
  'not_model_inputs':'这些全量质量诊断包含用户全部输入记录，不作推荐时点状态或模型特征；不用未来组计数证明历史可见。',
  'denominators':'字段比例分母为完整主输入记录数；各问题和重复线索可重叠，不能相加为删除数。',
  'duplicate_storage':'本次无已证明同一事件重复存储的依据，未去重，映射仅表头；不是证明重复存储不存在。',
  'time_policy':'timestamp保留Unix秒；time按UTC+08:00解释，不再加8小时；date原值及未解决业务含义保留。',
 }

def load_daily_lengths(path):
 """读取 path 指定的视频日表，返回规范视频 ID 到各有效正时长集合的映射，以及含文件指纹和时长状态统计的字典。"""
 path=Path(path).resolve();before=path.stat();lengths,states=defaultdict(set),Counter()
 with path.open('rb') as raw:
  hashed=HashingRaw(raw)
  with io.TextIOWrapper(io.BufferedReader(hashed),encoding='utf-8-sig',newline='') as stream:
   reader=csv.DictReader(stream,strict=True)
   require(reader.fieldnames is not None and {'video_id','video_duration'}<=set(reader.fieldnames),'Daily source lacks required fields')
   records=0
   for records,row in enumerate(reader,1):
    require(None not in row and all(v is not None for v in row.values()),f'Malformed daily record {records}')
    video=normalize_id(row['video_id']);value,status=numeric(row['video_duration'],positive=True);states[status]+=1
    if video is not None:
     lengths[video]
     if status=='valid': lengths[video].add(value)
   digest,byte_count=hashed.digest.hexdigest(),hashed.byte_count
 after=path.stat();require(signature(before)==signature(after) and byte_count==before.st_size,'Daily source changed or not fully read')
 return dict(lengths),{'path':str(path),'sha256':digest,'size_bytes':byte_count,'records':records,'mtime_ns_before':str(before.st_mtime_ns),'mtime_ns_after':str(after.st_mtime_ns),'length_status_counts':dict(states),'videos':len(lengths),'videos_without_valid_positive_length':sum(not v for v in lengths.values()),'videos_with_multiple_valid_positive_lengths':sum(len(v)>1 for v in lengths.values())}

def prepare_user_block(block):
 """从同一用户的连续输入行 block 构造重复候选键，返回预处理记录列表、各键计数、首行号、跨日期线索对应的日期集合和候选组汇总。"""
 counts={k:Counter() for k in ('full','uvt','ut','cross')};first={k:{} for k in counts};dates,prepared=defaultdict(set),[]
 for row in block:
  user,video,ts=normalize_id(row[0]),normalize_id(row[1]),finite_timestamp(row[6])
  full,cross=tuple(row[:8]),tuple(row[:5]+row[6:8])
  keys={'full':full,'cross':cross,'uvt':(user,video,ts) if user is not None and video is not None and ts is not None else None,'ut':(user,ts) if user is not None and ts is not None else None}
  for kind,key in keys.items():
   if key is not None: counts[kind][key]+=1;first[kind].setdefault(key,row[9])
  dates[cross].add(row[5]);prepared.append((row,user,video,ts,keys))
 summaries={}
 for kind in ('full','uvt','ut','cross'):
  vals=[n for key,n in counts[kind].items() if (len(dates[key])>1 if kind=='cross' else n>1)]
  summaries[kind]={'groups':len(vals),'involved_records':sum(vals),'excess_over_one_per_group':sum(n-1 for n in vals)}
 return prepared,counts,first,dates,summaries

def annotate_prepared(item,counts,first,dates,daily_lengths,date_cache):
 """为预处理记录 item 生成质量字段。counts 和 first 分别存各类候选键的计数和首行号，dates 存跨日期比较键对应的日期集合。

 daily_lengths 提供各视频的日表有效正时长集合，date_cache 缓存并复用原始日期文本的解析结果。返回按输出列顺序排列的新增值列表及本行的复核原因代码列表。
 """
 row,user,video,ts,keys=item
 pd,ps=numeric(row[2]);vd,vs=numeric(row[3],positive=True);wr,ws=numeric(row[7]);dt,tstatus=parse_time(row[4])
 if row[5] not in date_cache: date_cache[row[5]]=parse_date(row[5])
 day,dstatus=date_cache[row[5]]
 trel=('consistent' if time_seconds(dt)==ts else 'different') if dt is not None and ts is not None else 'not_comparable'
 drel=('same_calendar_date' if day==dt.date() else 'different_calendar_date') if day is not None and dt is not None else 'not_comparable'
 ratio,diff,rrel='','','not_computable'
 if ps==vs=='valid':
  ratio=str(pd/vd)
  if ws=='valid': diff=str(abs(wr-pd/vd));rrel='exact_equal' if wr*vd==pd else 'different'
  else: rrel='original_unusable'
 candidates={kind:(counts[kind][key],first[kind][key]) if key is not None else (0,'') for kind,key in keys.items()}
 variants=len(dates[keys['cross']]);values=daily_lengths.get(video)
 if values is None: ds,dv='video_absent',''
 elif not values: ds,dv='no_valid_positive_length',''
 elif len(values)==1: ds,dv='valid_unique',str(next(iter(values)))
 else: ds,dv='conflicting_valid_lengths',''
 if vs!='valid': lrel='main_unusable'
 elif ds in ('video_absent','no_valid_positive_length'): lrel='daily_unavailable'
 elif ds=='conflicting_valid_lengths': lrel='conflicting_daily_lengths'
 else: lrel='same' if vd in values else 'different'
 reasons=[]
 for state,code in ((ps,'PD_UNUSABLE'),(vs,'VD_UNUSABLE'),(ws,'WR_UNUSABLE'),(tstatus,'TIME_UNUSABLE'),(dstatus,'DATE_UNUSABLE')):
  if state!='valid': reasons.append(code)
 if ts is None: reasons.append('TS_UNUSABLE')
 if trel=='different': reasons.append('TIME_TS_DIFF')
 if drel=='different_calendar_date': reasons.append('DATE_TIME_DIFF')
 for kind,code in (('full','DUP_ALL8'),('uvt','DUP_UVT'),('ut','SAME_USER_TIME')):
  if candidates[kind][0]>1: reasons.append(code)
 if variants>1: reasons.append('CROSS_DATE_FIELDS')
 if ds in ('video_absent','no_valid_positive_length'): reasons.append('DAILY_LENGTH_UNAVAILABLE')
 elif ds=='conflicting_valid_lengths': reasons.append('DAILY_LENGTH_CONFLICT')
 if lrel=='different': reasons.append('MAIN_DAILY_LENGTH_DIFF')
 if rrel=='different': reasons.append('WATCH_RATIO_RECOMPUTE_DIFF')
 if ps=='valid' and pd==Decimal('999639'): reasons.append('PD_OBSERVED_MAX')
 if ws=='valid' and wr==Decimal('573.4571428571429'): reasons.append('WR_OBSERVED_MAX')
 impacts=sorted({impact for code in reasons for impact in REASON_DEFINITIONS[code][1]})
 added=[ps,str(int(ps=='valid')),vs,str(int(vs=='valid')),ws,str(int(ws=='valid')),tstatus,dstatus,trel,drel,ratio,diff,rrel,str(candidates['full'][0]),candidates['full'][1],str(candidates['uvt'][0]),candidates['uvt'][1],str(candidates['ut'][0]),candidates['ut'][1],str(candidates['cross'][0]),str(variants),candidates['cross'][1],ds,dv,lrel,'|'.join(reasons),'|'.join(impacts),'not_assessed','not_assessed','retained_pending_verification' if reasons else 'retained_field_checks_only']
 require(len(added)==len(ADDED_COLUMNS),'Schema mismatch')
 return added,reasons

def process_csv(source,daily_source,output_dir,*,progress_every=2000000):
 """读取分组后的主交互 CSV 路径 source 和视频日表路径 daily_source，按连续用户块标记质量，保留所有原位置。

 在新目录 output_dir 写入完整记录、字段说明及仅含表头的确认重复映射。progress_every 是打印进度的记录间隔（0 关闭）。返回输入输出指纹、质量计数、重复线索汇总与核查结果。
 """
 source,daily_source,output_dir=(Path(p).resolve() for p in (source,daily_source,output_dir))
 require(source!=daily_source and output_dir not in (source,daily_source),'Distinct paths required')
 if output_dir.exists(): raise FileExistsError('Refusing to overwrite output directory')
 daily,daily_evidence=load_daily_lengths(daily_source);output_dir.mkdir(parents=True,exist_ok=False)
 paths={k:output_dir/name for k,name in OUTPUT_NAMES.items()};write_json(paths['schema'],schema_document())
 with paths['confirmed_duplicate_mapping'].open('x',encoding='utf-8',newline='') as f: csv.writer(f,lineterminator='\n').writerow(MAPPING_COLUMNS)
 before,started=source.stat(),time.monotonic();stats,reasons_count=Counter(),Counter()
 nstates={k:Counter() for k in ('play_duration','video_duration','watch_ratio')}
 relations={k:Counter() for k in ('ratio','time_timestamp','date_time','main_daily_length','daily_length')}
 dup={k:Counter() for k in ('full','uvt','ut','cross')};groups,targets=Counter(),Counter()
 iu,iv,ou,ov,seen,date_cache=set(),set(),set(),set(),set(),{};max_block=0
 with localcontext() as ctx:
  ctx.prec,ctx.Emax,ctx.Emin=80,MAX_EMAX,MIN_EMIN
  with source.open('rb') as raw,paths['main'].open('xb',buffering=1048576) as out:
   hashed,written=HashingRaw(raw),HashingTextWriter(out);writer=csv.writer(written,lineterminator='\n');writer.writerow(SOURCE_COLUMNS+ADDED_COLUMNS)
   def flush(block):
    """按原顺序为同一用户的连续记录 block 写出质量字段，并累计字段状态、原因和候选组计数，返回 None。"""
    nonlocal max_block
    if not block: return
    max_block=max(max_block,len(block));prepared,counts,first,dates,summaries=prepare_user_block(block)
    for k,v in summaries.items(): dup[k].update(v)
    for item in prepared:
     row,user,video=item[:3];added,reasons=annotate_prepared(item,counts,first,dates,daily,date_cache);writer.writerow(row+added)
     stats['output_records']+=1;stats['records_with_any_quality_review_reason']+=int(bool(reasons));reasons_count.update(reasons)
     for k,i in (('play_duration',0),('video_duration',2),('watch_ratio',4)): nstates[k][added[i]]+=1
     for k,i in (('ratio',12),('time_timestamp',8),('date_time',9),('main_daily_length',24),('daily_length',22)): relations[k][added[i]]+=1
     if user is not None: ou.add(user)
     if video is not None: ov.add(video)
   with io.TextIOWrapper(io.BufferedReader(hashed),encoding='utf-8-sig',newline='') as stream:
    reader=csv.reader(stream,strict=True);require(next(reader,None)==SOURCE_COLUMNS,'Unexpected N2 header');block,previous=[],None
    for record,row in enumerate(reader,1):
     require(len(row)==len(SOURCE_COLUMNS),f'Unexpected fields at {record}');require(row[8]=='F1' and row[9]==str(record),f'Unexpected source locator at {record}')
     user,video=normalize_id(row[0]),normalize_id(row[1]);require(row[10]==(user or '') and row[12]==(video or ''),f'Normalized identity differs at {record}')
     if user is not None: iu.add(user)
     if video is not None: iv.add(video)
     key=('valid',user) if user is not None else ('invalid_raw',row[0])
     if key!=previous:
      flush(block);require(key not in seen,'A user reappears in a noncontiguous block; partial output is not certified');seen.add(key);previous,block=key,[]
     block.append(row);stats['input_records']+=1;groups[row[19]]+=1;targets[row[20] or 'non_target']+=1
     if progress_every and record%progress_every==0: print(json.dumps({'stage':'quality_full_records','input_records':record,'output_records':stats['output_records'],'elapsed_seconds':round(time.monotonic()-started,1)}),flush=True)
    flush(block);source_digest,source_bytes=hashed.digest.hexdigest(),hashed.byte_count
   output_digest,output_bytes=written.digest.hexdigest(),written.byte_count
 after=source.stat();checks={'source_fully_consumed_and_metadata_unchanged':signature(before)==signature(after) and source_bytes==before.st_size,'all_input_records_output_once_in_original_order':stats['input_records']==stats['output_records'],'all_original_22_fields_preserved_by_construction':True,'user_blocks_contiguous_verified_for_complete_source':True,'input_output_valid_user_sets_identical':iu==ou,'input_output_valid_video_sets_identical':iv==ov,'no_confirmed_duplicate_storage_decision_or_removal':True,'one_daily_diagnostic_lookup_per_record_no_row_expansion':sum(relations['daily_length'].values())==stats['input_records'],'intermediate_positions_preserved_no_session_reconnection':True}
 require(all(checks.values()),'Quality processing checks failed')
 stats.update({'input_users':len(iu),'input_videos':len(iv),'output_users':len(ou),'output_videos':len(ov),'removed_records_unique':0,'confirmed_duplicate_mapping_records':0,'maximum_buffered_user_block_records':max_block,'user_blocks':len(seen)})
 outputs={'main':{'path':str(paths['main']),'sha256':output_digest,'size_bytes':output_bytes,'records':stats['output_records']}}
 for k in ('confirmed_duplicate_mapping','schema'): outputs[k]=fingerprint(paths[k])
 outputs['confirmed_duplicate_mapping']['records']=0
 return {'source':{'path':str(source),'sha256':source_digest,'size_bytes':source_bytes,'mtime_ns_before':str(before.st_mtime_ns),'mtime_ns_after':str(after.st_mtime_ns)},'daily_source':daily_evidence,'outputs':outputs,'counts':dict(stats),'duplicate_candidates':{k:dict(v) for k,v in dup.items()},'numeric_status_counts':{k:dict(v) for k,v in nstates.items()},'relation_counts':{k:dict(v) for k,v in relations.items()},'quality_reason_record_counts':dict(reasons_count),'quality_reason_denominator':stats['input_records'],'group_record_counts':dict(groups),'target_record_counts':dict(targets),'checks':checks,'processing_stages':[{'stage':'quality_annotation_full_records','input':{'users':len(iu),'videos':len(iv),'records':stats['input_records']},'output':{'users':len(ou),'videos':len(ov),'records':stats['output_records']},'basis':'已确认字段规则；重复、日期、来源差异仅标待核实，无证明不去重。','not_retained':{'unique_records':0,'reasons':[]}}]}
