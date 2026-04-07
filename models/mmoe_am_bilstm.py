# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
# # ===================== 专家：AM-BiLSTM =====================
# class AM_BiLSTM_Expert(nn.Module):
#     def __init__(self, input_dim, hidden_dim):
#         super().__init__()
#         self.bilstm = nn.LSTM(
#             input_size=input_dim,
#             hidden_size=hidden_dim,
#             num_layers=2,
#             bidirectional=True,
#             batch_first=True,
#             dropout=0.1
#         )
#         self.attn = nn.Sequential(
#             nn.Linear(hidden_dim * 2, hidden_dim),
#             nn.Tanh(),
#             nn.Linear(hidden_dim, 1)
#         )
#
#     def forward(self, x):
#         lstm_out, _ = self.bilstm(x)
#         attn_score = self.attn(lstm_out)
#         attn_weight = torch.softmax(attn_score, dim=1)
#         out = torch.sum(attn_weight * lstm_out, dim=1)
#         return out
#
# # ===================== 门控网络 =====================
# class Gate(nn.Module):
#     def __init__(self, input_dim, num_experts):
#         super().__init__()
#         self.global_pool = nn.AdaptiveAvgPool1d(1)
#         self.fc = nn.Linear(input_dim, num_experts)
#
#     def forward(self, x):
#         x = x.transpose(1, 2)
#         x = self.global_pool(x).squeeze(-1)
#         return torch.softmax(self.fc(x), dim=-1)
#
# # ===================== MMoE 核心 =====================
# class MMoE(nn.Module):
#     def __init__(self, input_dim, hidden_dim, num_experts, num_tasks=2):
#         super().__init__()
#         self.experts = nn.ModuleList([
#             AM_BiLSTM_Expert(input_dim, hidden_dim) for _ in range(num_experts)
#         ])
#         self.gates = nn.ModuleList([
#             Gate(input_dim, num_experts) for _ in range(num_tasks)
#         ])
#         self.task_head = nn.Linear(hidden_dim * 2, hidden_dim)
#
#     def forward(self, x):
#         expert_outs = [e(x) for e in self.experts]
#         expert_outs = torch.stack(expert_outs, dim=1)
#
#         task_outputs = []
#         for gate in self.gates:
#             g = gate(x).unsqueeze(-1)
#             fused = torch.sum(g * expert_outs, dim=1)
#             task_outputs.append(self.task_head(fused))
#         return task_outputs
#
# # ===================== 最终模型 =====================
# class MMoE_AM_BiLSTM(nn.Module):
#     def __init__(self, input_dim=11, hidden_dim=64, num_experts=4):
#         super().__init__()
#         self.mmoe = MMoE(input_dim, hidden_dim, num_experts)
#         self.fc_in = nn.Linear(hidden_dim, 1)
#         self.fc_out = nn.Linear(hidden_dim, 1)
#
#     def forward(self, x):
#         pred_inflow, pred_outflow = self.mmoe(x)
#         inflow = self.fc_in(pred_inflow)
#         outflow = self.fc_out(pred_outflow)
#         # inflow = torch.clamp(inflow, min=0.0)
#         # outflow = torch.clamp(outflow, min=0.0)
#         return torch.cat([inflow, outflow], dim=-1)
#
# __all__ = ["MMoE_AM_BiLSTM"]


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
            dropout=0.0
        )

        # ===================== 【改动 1】加 Dropout 层
        # self.dropout = nn.Dropout(0.1)

        self.attn = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.bilstm(x)

        # ===================== 【改动 1 位置】LSTM输出 → Dropout → Attention
        # lstm_out = self.dropout(lstm_out)

        attn_score = self.attn(lstm_out)
        # 加了以后两个任务产生差距
        # attn_score = torch.tanh(attn_score)
        attn_weight = torch.softmax(attn_score, dim=1)
        out = torch.sum(attn_weight * lstm_out, dim=1)
        return out

# ===================== 门控网络 =====================
# class Gate(nn.Module):
#     def __init__(self, input_dim, num_experts):
#         super().__init__()
#         self.global_pool = nn.AdaptiveAvgPool1d(1)
#         self.fc = nn.Linear(input_dim, num_experts)
#
#     def forward(self, x):
#         x = x.transpose(1, 2)
#         x = self.global_pool(x).squeeze(-1)
#         return torch.softmax(self.fc(x), dim=-1)
class Gate(nn.Module):
    def __init__(self, input_dim, num_experts):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_experts)  # ✅ 论文：线性层

    def forward(self, x):
        x = x.mean(dim=1)                            # ✅ 仅用于维度匹配（行业标准）
        return torch.softmax(self.fc(x), dim=-1)     # ✅ 论文：Softmax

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

        # ===================== 【改动 2】再加一个 Dropout
        # self.dropout = nn.Dropout(0.1)

        # self.task_head = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x):
        expert_outs = [e(x) for e in self.experts]
        expert_outs = torch.stack(expert_outs, dim=1)

        task_outputs = []
        for gate in self.gates:
            g = gate(x).unsqueeze(-1)
            fused = torch.sum(g * expert_outs, dim=1)

            # ===================== 【改动 2 位置】专家融合后 → Dropout → 任务头
            # fused = self.dropout(fused)

            task_outputs.append(fused)
        return task_outputs

# ===================== 最终模型 =====================
class MMoE_AM_BiLSTM(nn.Module):
    def __init__(self, input_dim=11, hidden_dim=64, num_experts=4):
        super().__init__()
        self.mmoe = MMoE(input_dim, hidden_dim, num_experts)
        self.fc_in = nn.Linear(hidden_dim * 2, 1)
        self.fc_out = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        pred_inflow, pred_outflow = self.mmoe(x)
        inflow = self.fc_in(pred_inflow)
        outflow = self.fc_out(pred_outflow)
        # inflow = torch.clamp(inflow, min=0.0)
        # outflow = torch.clamp(outflow, min=0.0)
        return torch.cat([inflow, outflow], dim=-1)

__all__ = ["MMoE_AM_BiLSTM"]


