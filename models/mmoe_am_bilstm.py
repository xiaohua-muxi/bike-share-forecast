# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
# class Expert(nn.Module):
#     """优化：增加层+dropout，避免维度骤降"""
#     def __init__(self, input_dim, hidden_dim):
#         super().__init__()
#         self.fc1 = nn.Linear(input_dim, hidden_dim * 2)
#         self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
#         self.dropout = nn.Dropout(0.2)
#
#     def forward(self, x):
#         x = F.relu(self.fc1(x))
#         x = self.dropout(x)
#         x = F.relu(self.fc2(x))
#         return x
#
#
# class Gate(nn.Module):
#     """优化：增加隐藏层，提升门控能力"""
#     def __init__(self, input_dim, num_experts):
#         super().__init__()
#         self.fc1 = nn.Linear(input_dim, input_dim // 2)
#         self.fc2 = nn.Linear(input_dim // 2, num_experts)
#
#     def forward(self, x):
#         x = F.relu(self.fc1(x))
#         return F.softmax(self.fc2(x), dim=-1)
#
#
# class MMoE(nn.Module):
#     """MMoE多门混合专家结构（核心不变）"""
#     def __init__(self, input_dim, hidden_dim, num_experts=4, num_tasks=2):
#         super().__init__()
#         self.num_tasks = num_tasks
#         self.num_experts = num_experts
#         self.experts = nn.ModuleList([Expert(input_dim, hidden_dim) for _ in range(num_experts)])
#         self.gates = nn.ModuleList([Gate(input_dim, num_experts) for _ in range(num_tasks)])
#
#     def forward(self, x):
#         expert_outputs = [e(x) for e in self.experts]
#         expert_outputs = torch.stack(expert_outputs, dim=1)
#
#         task_outputs = []
#         for gate in self.gates:
#             gate_weights = gate(x).unsqueeze(-1)
#             weighted_expert = torch.sum(gate_weights * expert_outputs, dim=1)
#             task_outputs.append(weighted_expert)
#         return task_outputs
#
#
# class AttentionLayer(nn.Module):
#     """优化：增加dropout，防止过拟合"""
#     def __init__(self, hidden_dim):
#         super().__init__()
#         self.attn_weight = nn.Linear(hidden_dim, 1)
#         self.dropout = nn.Dropout(0.1)
#
#     def forward(self, x):
#         attn_scores = self.attn_weight(x).squeeze(-1)
#         attn_weights = F.softmax(attn_scores, dim=-1).unsqueeze(-1)
#         attn_weights = self.dropout(attn_weights)
#         weighted_out = torch.sum(attn_weights * x, dim=1)
#         return weighted_out
#
#
# class MMoE_AM_BiLSTM(nn.Module):
#     """核心模型：适配修正后的数据+提升拟合能力"""
#     def __init__(self, input_dim, hidden_dim=64, num_experts=4):
#         super().__init__()
#         # 优化：2层BiLSTM+dropout，提升时序特征提取
#         self.bilstm = nn.LSTM(
#             input_dim, hidden_dim,
#             batch_first=True,
#             bidirectional=True,
#             num_layers=2,
#             dropout=0.2,
#         )
#         # 注意力层（优化后）
#         self.attention = AttentionLayer(hidden_dim * 2)
#         # MMoE多任务层
#         self.mmoe = MMoE(hidden_dim * 2, hidden_dim, num_experts=num_experts, num_tasks=2)
#         # 输出层（新增非负约束）
#         self.fc_inflow = nn.Linear(hidden_dim, 1)
#         self.fc_outflow = nn.Linear(hidden_dim, 1)
#         self.relu = nn.ReLU()  # 确保预测值非负
#
#     def forward(self, x):
#         # 1. BiLSTM层
#         lstm_out, _ = self.bilstm(x)
#         # 2. 注意力层
#         attn_out = self.attention(lstm_out)
#         # 3. MMoE多任务层
#         task1_out, task2_out = self.mmoe(attn_out)
#         # 4. 输出层（非负约束）
#         inflow_pred = self.relu(self.fc_inflow(task1_out))
#         outflow_pred = self.relu(self.fc_outflow(task2_out))
#         # 合并输出
#         return torch.cat([inflow_pred, outflow_pred], dim=1)
#
#
# __all__ = ["MMoE_AM_BiLSTM", "MMoE", "AttentionLayer", "Expert", "Gate"]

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
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.bilstm(x)
        attn_score = self.attn(lstm_out)
        attn_weight = torch.softmax(attn_score, dim=1)
        out = torch.sum(attn_weight * lstm_out, dim=1)
        return out

# ===================== 门控网络 =====================
class Gate(nn.Module):
    def __init__(self, input_dim, num_experts):
        super().__init__()
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.global_pool(x).squeeze(-1)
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
        self.task_head = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x):
        expert_outs = [e(x) for e in self.experts]
        expert_outs = torch.stack(expert_outs, dim=1)

        task_outputs = []
        for gate in self.gates:
            g = gate(x).unsqueeze(-1)
            fused = torch.sum(g * expert_outs, dim=1)
            task_outputs.append(self.task_head(fused))
        return task_outputs

# ===================== 最终模型 =====================
class MMoE_AM_BiLSTM(nn.Module):
    def __init__(self, input_dim=11, hidden_dim=64, num_experts=4):
        super().__init__()
        self.mmoe = MMoE(input_dim, hidden_dim, num_experts)
        self.fc_in = nn.Linear(hidden_dim, 1)
        self.fc_out = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        pred_inflow, pred_outflow = self.mmoe(x)
        inflow = self.fc_in(pred_inflow)
        outflow = self.fc_out(pred_outflow)
        # inflow = torch.clamp(inflow, min=0.0)
        # outflow = torch.clamp(outflow, min=0.0)
        return torch.cat([inflow, outflow], dim=-1)

__all__ = ["MMoE_AM_BiLSTM"]