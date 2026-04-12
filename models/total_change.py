import torch
import torch.nn as nn


class SimpleBiTaskLSTMWithEmbedding(nn.Module):
    """
    支持站点 Embedding 的 LSTM 模型
    - 输入：
        x: (batch, seq_len, input_dim)   # 15维特征（连续+周期性时间+节假日）
        sid: (batch,)                     # 站点编码整数
    - 输出：
        (batch, 2)  # inflow, outflow
    """

    def __init__(self, num_stations, embedding_dim=8, input_dim=15, hidden_dim=64):
        super().__init__()
        # 站点 Embedding 层
        self.station_embed = nn.Embedding(num_stations, embedding_dim)

        # LSTM 输入维度 = 原始特征维度 + embedding 维度
        self.lstm = nn.LSTM(
            input_size=input_dim + embedding_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.2)

        # 双任务预测头（inflow / outflow）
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

    def forward(self, x, sid):
        """
        x:  (batch, seq_len, input_dim)
        sid: (batch,)
        """
        # 获取站点 embedding
        emb = self.station_embed(sid)  # (batch, embedding_dim)
        emb = emb.unsqueeze(1).expand(-1, x.size(1), -1)  # (batch, seq_len, embedding_dim)

        # 拼接特征
        x = torch.cat([x, emb], dim=-1)  # (batch, seq_len, input_dim+embedding_dim)

        # LSTM
        out, _ = self.lstm(x)
        feat = out[:, -1, :]  # 取最后一个时间步的输出
        feat = self.norm(feat)
        feat = self.dropout(feat)

        pred_in = self.head_in(feat)
        pred_out = self.head_out(feat)
        return torch.cat([pred_in, pred_out], dim=-1)


__all__ = ["SimpleBiTaskLSTMWithEmbedding"]