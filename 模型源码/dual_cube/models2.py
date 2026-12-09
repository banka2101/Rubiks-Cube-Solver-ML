"""二阶专用 Policy-Value 网络。

它和颜色 CNN 完全不是一个模型：颜色 CNN 处理图片；这里处理 24 个离散
贴纸编号。Policy head 给 18 个动作打分，Value head 估计还原剩余步数。
"""

from __future__ import annotations

import torch
from torch import nn


class PolicyValueNet2(nn.Module):
    """带颜色/位置嵌入的残差 MLP。"""

    def __init__(
        self,
        embed_dim: int = 32,
        hidden_dim: int = 512,
        blocks: int = 6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.config_dict = {
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "blocks": blocks,
            "dropout": dropout,
        }
        self.color_embedding = nn.Embedding(6, embed_dim)
        self.position_embedding = nn.Parameter(torch.randn(1, 24, embed_dim) * 0.02)
        self.input = nn.Sequential(
            nn.Flatten(),
            nn.Linear(24 * embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            for _ in range(blocks)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, 18)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.color_embedding(state.long()) + self.position_embedding
        features = self.input(tokens)
        for block in self.blocks:
            features = features + block(features)
        features = self.norm(features)
        return self.policy_head(features), torch.nn.functional.softplus(
            self.value_head(features).squeeze(-1)
        )
