"""SASRec 基线模型模块，使用同一张视频嵌入表编码观看历史并为目标与对照视频打分。"""

import torch
from torch import Tensor, nn


class _AttentionBlock(nn.Module):
    """按构造参数指定的嵌入维度、头数、前馈维度和丢弃概率创建一个自注意力编码层。"""

    def __init__(self, embedding_dim, num_heads, ffn_dim, dropout):
        """初始化编码层，无返回值。

        embedding_dim 为各位置的表示维度，num_heads 为注意力头数，
        ffn_dim 为前馈网络的隐藏维度，dropout 为随机丢弃概率。
        """
        super().__init__()
        self.attention_norm = nn.LayerNorm(embedding_dim)
        self.attention = nn.MultiheadAttention(
            embedding_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, ffn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embedding_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, states, blocked, padding):
        """更新 states（批次、序列长度、表示维度），返回同形状的位置表示。

        blocked 指定每个样本、每个注意力头禁止关注的位置对；
        padding 标记需在输出中清零的填充位置。
        """
        normalized = self.attention_norm(states)
        attention, _ = self.attention(
            normalized, normalized, normalized, attn_mask=blocked, need_weights=False
        )
        states = states + self.dropout(attention)
        states = states + self.dropout(self.ffn(self.ffn_norm(states)))
        return states.masked_fill(padding, 0)


class SASRec(nn.Module):
    """按照 __init__ 的词表和网络参数创建序列模型，用历史向量与目标、对照视频嵌入的点积打分。"""

    def __init__(self, *, query_count=7263, max_len=10, embedding_dim=32,
                 num_heads=2, num_layers=1, ffn_dim=64, dropout=0.0):
        """初始化 SASRec 模型，无返回值。

        query_count 为视频查询索引总数（含 PAD 和 UNK），max_len 为最大历史长度，
        embedding_dim 为嵌入维度，num_heads 为每层注意力头数，num_layers 为编码层数，
        ffn_dim 为各层前馈网络的隐藏维度，dropout 为随机丢弃概率。
        """
        super().__init__()
        if query_count < 3 or min(max_len, embedding_dim, num_heads, num_layers, ffn_dim) < 1:
            raise ValueError("Invalid vocabulary size, sequence length or layer dimensions")
        if embedding_dim % num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")
        self.video_embedding = nn.Embedding(query_count, embedding_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_len, embedding_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            _AttentionBlock(embedding_dim, num_heads, ffn_dim, dropout) for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(embedding_dim)
        self.empty_history = nn.Parameter(torch.zeros(embedding_dim))
        self.num_heads = num_heads
        self.register_buffer("positions", torch.arange(max_len), persistent=False)

    def encode_sequence(self, history_query_indices: Tensor, history_mask: Tensor,
                        *, check_values: bool = True) -> Tensor:
        """按因果顺序编码历史，返回形状为 [批次, 长度, 嵌入维度] 的张量，填充位置为零。

        history_query_indices 为每行历史的视频查询索引，history_mask 以 1 标记真实位置、
        0 标记填充位置。check_values 控制是否检查掩码取值、索引范围及两者的一致性。
        """
        if history_query_indices.ndim != 2 or history_mask.shape != history_query_indices.shape:
            raise ValueError("Expected matching [batch, length] history indices and masks")
        batch, length = history_query_indices.shape
        if batch == 0 or not 1 <= length <= self.position_embedding.num_embeddings:
            raise ValueError("Empty batch or unsupported sequence length")
        if history_query_indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer history query indices")
        real = history_mask == 1
        if check_values and ((~real & (history_mask != 0)) | (real != (history_query_indices != 0))
                             | (history_query_indices < 0)
                             | (history_query_indices >= self.video_embedding.num_embeddings)).any():
            raise ValueError("Invalid history query index or inconsistent PAD mask")

        slots = self.positions[:length]
        previous_or_self = slots[:, None] >= slots[None, :]
        visible = real[:, :, None] & real[:, None, :] & previous_or_self
        # A PAD query attends only to itself so every softmax has a finite
        # entry, including in an all-PAD row. Real queries cannot see that slot.
        visible = visible | (~real[:, :, None] & (slots[:, None] == slots[None, :]))
        blocked = (~visible).repeat_interleave(self.num_heads, dim=0)
        padding = ~real.unsqueeze(-1)

        states = self.video_embedding(history_query_indices) + self.position_embedding(slots)
        states = self.input_dropout(states.masked_fill(padding, 0))
        for block in self.blocks:
            states = block(states, blocked, padding)
        return self.output_norm(states).masked_fill(padding, 0)

    def encode_history(self, history_query_indices: Tensor, history_mask: Tensor,
                       *, check_values: bool = True) -> Tensor:
        """返回每行历史最后一个真实位置的向量，全填充行使用可学习的空历史向量。

        history_query_indices 为逐位置的视频查询索引，history_mask 以 1 标记真实位置、
        0 标记填充位置，check_values 控制是否校验索引和掩码取值。
        """
        states = self.encode_sequence(history_query_indices, history_mask, check_values=check_values)
        slots = self.positions[:states.size(1)].expand_as(history_mask)
        last = slots.masked_fill(history_mask == 0, -1).amax(dim=1)
        batch = torch.arange(states.size(0), device=states.device)
        last_state = states[batch, last.clamp_min(0)]
        return torch.where(last[:, None] >= 0, last_state, self.empty_history)

    def forward(self, history_query_indices: Tensor, history_mask: Tensor,
                target_query_index: Tensor, contrast_query_index: Tensor,
                *, check_values: bool = True) -> tuple[Tensor, Tensor]:
        """计算点积分数，依次返回目标和对照分数张量，两者均为每个样本一个值。

        history_query_indices 为历史视频查询索引，history_mask 以 1 标记真实位置、
        0 标记填充位置。target_query_index 与 contrast_query_index 分别指定每行的目标和
        对照视频查询索引，check_values 控制是否校验历史、掩码与打分索引的取值。
        """
        state = self.encode_history(history_query_indices, history_mask, check_values=check_values)
        for indices in (target_query_index, contrast_query_index):
            if indices.shape != (state.size(0),) or indices.dtype not in (torch.int32, torch.int64):
                raise ValueError("Expected one integer target and contrast query index per row")
            # The frozen vocabulary uses 0 for PAD and the final index for UNK.
            if check_values and ((indices <= 0) | (indices >= self.video_embedding.num_embeddings - 1)).any():
                raise ValueError("Target and contrast must be real video queries")
        target_score = (state * self.video_embedding(target_query_index)).sum(dim=-1)
        contrast_score = (state * self.video_embedding(contrast_query_index)).sum(dim=-1)
        return target_score, contrast_score
