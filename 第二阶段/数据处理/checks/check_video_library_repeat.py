"""Repeat the full production build into a fresh verification directory; keep it."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from common import ROOT, fingerprint, load_json, now, require, write_json
import video_library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=ROOT / "第二阶段/预处理数据/v2-video-library-2026-12-07-01")
    parser.add_argument("--evidence", type=Path, default=ROOT / "第二阶段/统计依据/训练视频库重复执行核对_2026-12-07.json")
    args = parser.parse_args()
    require(not args.evidence.exists(), "重复执行核对证据已存在，拒绝覆盖")
    started = now()
    run = load_json(args.library / "run.json")
    frozen = load_json(args.library / "library_manifest.json")
    require(run["status"] == "PASS" and frozen["frozen"] is True, "正式库未就绪")
    before = fingerprint(args.library / "library_manifest.json")
    for item in run["code_and_dictionary"]:
        require(fingerprint(item["path"])["sha256"] == item["sha256"], "生产代码/测试/说明已变化")
    for item in run["inputs"].values():
        require(fingerprint(item["path"])["sha256"] == item["sha256"], "锁定输入已变化")
    output = ROOT / "tmp" / ("video_library_repeat_" + uuid4().hex)
    output.mkdir()
    result = video_library.build(run["inputs"]["filtered_train"]["path"], run["inputs"]["attributes"]["path"],
                                 output, {"records": run["result"]["training_records"], "videos": frozen["M"]})
    comparisons = []
    for item in frozen["data_outputs"]:
        name = Path(item["path"]).name
        actual, original = fingerprint(output / name), fingerprint(args.library / name)
        require(actual["sha256"] == original["sha256"] == item["sha256"], f"重复执行字节不同: {name}")
        comparisons.append({"filename": name, "sha256": actual["sha256"], "byte_identical": True,
                            "repeat_output": actual, "frozen_output": original})
    require(fingerprint(args.library / "library_manifest.json")["sha256"] == before["sha256"], "正式冻结清单被改动")
    evidence = {"status": "PASS", "started_at_beijing": started, "finished_at_beijing": now(),
                "scope": "Same production implementation rerun over the entire locked training CSV into a fresh verification directory",
                "production_run": fingerprint(args.library / "run.json"), "frozen_manifest": before,
                "inputs": run["inputs"], "production_code_and_dictionary": run["code_and_dictionary"],
                "verification_directory": output.as_posix(), "result": result, "comparisons": comparisons,
                "formal_library_modified": False, "verification_copy_is_new_formal_library": False,
                "cleanup_performed": False, "verifier": fingerprint(Path(__file__)), "code_commit": None}
    write_json(args.evidence, evidence)
    print(f"repeat full build: PASS, {result['training_records']:,} records, {len(comparisons)} byte-identical files", flush=True)


if __name__ == "__main__":
    main()
