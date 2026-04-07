import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================== 专家：AM-BiLSTM =====================
class AM_BiLSTM_Expert(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.1
        )
        self.dropout = nn.Dropout(0.1)
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.bilstm(x)
        lstm_out = self.dropout(lstm_out)
        attn_score = self.attn(lstm_out)
        attn_weight = torch.softmax(attn_score, dim=1)
        out = torch.sum(attn_weight * lstm_out, dim=1)
        return out


# ===================== 门控网络 =====================
class Gate(nn.Module):
    def __init__(self, input_dim, num_experts):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        x = x.mean(dim=1)
        return torch.softmax(self.fc(x), dim=-1)


# ===================== MMoE 核心 =====================
class MMoE(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_experts, num_tasks=2):
        super().__init__()
        self.experts = nn.ModuleList([
            AM_BiLSTM_Expert(input_dim, hidden_dim) for _ in range(num_experts)
        ])
        self.gates = nn.ModuleList([
            Gate(input_dim, num_experts) for _ in range(num_tasks)
        ])
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        expert_outs = [e(x) for e in self.experts]
        expert_outs = torch.stack(expert_outs, dim=1)

        task_outputs = []
        for gate in self.gates:
            g = gate(x).unsqueeze(-1)
            fused = torch.sum(g * expert_outs, dim=1)
            fused = self.dropout(fused)
            task_outputs.append(fused)
        return task_outputs


# ===================== 最终模型（改进版：双任务独立平衡） =====================
class MMoE_AM_BiLSTM_Improved(nn.Module):
    def __init__(self, input_dim=11, hidden_dim=64, num_experts=4):
        super().__init__()
        self.mmoe = MMoE(input_dim, hidden_dim, num_experts)

        # ===================== 双任务独立头 + 独立正则（解决学习效率不一致） =====================
        self.task_inflow = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )
        self.task_outflow = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        feat_in, feat_out = self.mmoe(x)
        pred_in = self.task_inflow(feat_in)
        pred_out = self.task_outflow(feat_out)
        return torch.cat([pred_in, pred_out], dim=-1)


__all__ = ["MMoE_AM_BiLSTM_Improved"]