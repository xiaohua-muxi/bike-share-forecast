import numpy as np
import matplotlib.pyplot as plt
import torch
import os
from models.mmoe_am_bilstm import MMoE_AM_BiLSTM

# ===================== 固定配置 =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HIDDEN_DIM = 64
NUM_EXPERTS = 4
INPUT_DIM = 11
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "models", "mmoe_am_bilstm_best.pth")

# ===================== 加载测试集 =====================
print("加载测试集...")
X_test = np.load(os.path.join(DATA_DIR, "X_test_seq.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test_seq.npy"))
print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")

# ===================== 加载模型 =====================
print("加载模型...")
model = MMoE_AM_BiLSTM(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_experts=NUM_EXPERTS).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
model.eval()

# ===================== 批量预测（全量） =====================
print("开始预测...")
y_pred_list = []
batch_size = 1024
with torch.no_grad():
    for i in range(0, len(X_test), batch_size):
        batch_x = torch.tensor(X_test[i:i+batch_size], dtype=torch.float32).to(DEVICE)
        pred = model(batch_x)
        y_pred_list.append(pred.cpu().numpy())
y_pred = np.concatenate(y_pred_list, axis=0)

# ===================== 关键：抽取同一个站点的连续序列 =====================
np.random.seed(666)
sample_idx = np.random.randint(0, len(X_test) - 120)  # 连续120个小时

# 真实值 & 预测值
true_inflow = y_test[sample_idx:sample_idx+120, 0]
true_outflow = y_test[sample_idx:sample_idx+120, 1]
pred_inflow = y_pred[sample_idx:sample_idx+120, 0]
pred_outflow = y_pred[sample_idx:sample_idx+120, 1]

# ===================== 绘图 =====================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

plt.figure(figsize=(16, 8))

plt.subplot(2, 1, 1)
plt.plot(true_inflow, label='真实 Inflow（还车）', color='#1f77b4')
plt.plot(pred_inflow, label='预测 Inflow', color='#ff7f0e')
plt.title(f"单个站点连续120小时 Inflow 预测对比（随机索引={sample_idx}）")
plt.legend()
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(true_outflow, label='真实 Outflow（取车）', color='#1f77b4')
plt.plot(pred_outflow, label='预测 Outflow', color='#ff7f0e')
plt.title("Outflow 预测对比")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()