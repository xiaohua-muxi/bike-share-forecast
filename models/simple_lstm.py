import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================== 简单轻量LSTM（双任务独立头，适配你现有接口） =====================
class SimpleBiTaskLSTM(nn.Module):
    def __init__(self, input_dim=11, hidden_dim=64):
        super().__init__()

        # 主干LSTM
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=False,
            dropout=0.2
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.2)

        # ===================== 双任务独立头（解决学习效率不一致） =====================
        self.head_in = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.head_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        feat = out[:, -1, :]  # 取最后时刻
        feat = self.norm(feat)
        feat = self.dropout(feat)

        pred_in = self.head_in(feat)
        pred_out = self.head_out(feat)
        return torch.cat([pred_in, pred_out], dim=-1)


__all__ = ["SimpleBiTaskLSTM"]