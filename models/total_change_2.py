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
            num_layers=1,
            bidirectional=True,
            batch_first=True,
            dropout=0.2
        )
        self.dropout = nn.Dropout(0.2)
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
        self.dropout = nn.Dropout(0.2)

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


# ===================== 最终模型：适配你的架构 + 支持站点 Embedding =====================
class MMoE_AM_BiLSTM_Emb(nn.Module):
    def __init__(self, num_stations, embedding_dim=16, input_dim=15, hidden_dim=64, num_experts=4):
        super().__init__()

        # ===================== 你的核心升级：站点 Embedding =====================
        self.station_embedding = nn.Embedding(num_stations, embedding_dim)

        # 拼接后总输入维度
        self.mmoe_input_dim = input_dim + embedding_dim

        # ===================== MMoE + AM-BiLSTM =====================
        self.mmoe = MMoE(self.mmoe_input_dim, hidden_dim, num_experts, num_tasks=2)

        # ===================== 双任务独立头（保持你原有结构） =====================
        self.task_inflow = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1)
        )
        self.task_outflow = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, sid):
        """
        x:    (batch, seq_len, input_dim)    你的15维特征
        sid:  (batch,)                       站点ID
        """
        # ===================== 拼接 Embedding（完全适配你的数据） =====================
        emb = self.station_embedding(sid)  # (B, emb_dim)
        emb = emb.unsqueeze(1).repeat(1, x.size(1), 1)  # (B, seq_len, emb_dim)
        x = torch.cat([x, emb], dim=-1)  # (B, seq_len, 15+16=31)

        # MMoE 多任务学习
        feat_in, feat_out = self.mmoe(x)

        # 预测头
        pred_in = self.task_inflow(feat_in)
        pred_out = self.task_outflow(feat_out)

        return torch.cat([pred_in, pred_out], dim=-1)


__all__ = ["MMoE_AM_BiLSTM_Emb"]