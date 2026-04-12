import numpy as np
import matplotlib.pyplot as plt
import torch
import os
import joblib
from models.mmoe_am_bilstm_2 import MMoE_AM_BiLSTM_Improved

# ===================== 固定配置 =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HIDDEN_DIM = 64
NUM_EXPERTS = 4
INPUT_DIM = 11
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "models", "mmoe_am_bilstm_best.pth")

# ===================== 加载 scaler 用于反归一化 =====================
def load_minmax_scaler():
    scaler_path = os.path.join(DATA_DIR, "minmax_scaler.pkl")
    scaler = joblib.load(scaler_path)
    inflow_idx = 9
    outflow_idx = 10
    scaler_min = scaler.data_min_[[inflow_idx, outflow_idx]]
    scaler_max = scaler.data_max_[[inflow_idx, outflow_idx]]
    return scaler_min, scaler_max

def inverse_minmax(y_norm, scaler_min, scaler_max):
    range_vals = scaler_max - scaler_min
    range_vals[range_vals == 0] = 1e-8
    return y_norm * range_vals + scaler_min

# ===================== 加载测试集 =====================
print("加载测试集...")
X_test = np.load(os.path.join(DATA_DIR, "X_test_seq.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test_seq.npy"))
print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")

# ===================== 加载模型 =====================
print("加载模型...")
model = MMoE_AM_BiLSTM_Improved(
    input_dim=INPUT_DIM,
    hidden_dim=HIDDEN_DIM,
    num_experts=NUM_EXPERTS
).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
model.eval()

# ===================== 批量预测 =====================
print("开始预测...")
y_pred_list = []
batch_size = 1024
with torch.no_grad():
    for i in range(0, len(X_test), batch_size):
        batch_x = torch.tensor(X_test[i:i+batch_size], dtype=torch.float32).to(DEVICE)
        pred = model(batch_x)
        y_pred_list.append(pred.cpu().numpy())
y_pred = np.concatenate(y_pred_list, axis=0)

# ===================== 反归一化（真实值） =====================
scaler_min, scaler_max = load_minmax_scaler()
y_test_real = inverse_minmax(y_test, scaler_min, scaler_max)
y_pred_real = inverse_minmax(y_pred, scaler_min, scaler_max)

# ===================== 抽取 24 小时连续数据 =====================
np.random.seed(666)
sample_idx = np.random.randint(0, len(X_test) - 24)

true_inflow  = y_test_real[sample_idx:sample_idx+24, 0]
true_outflow = y_test_real[sample_idx:sample_idx+24, 1]
pred_inflow  = y_pred_real[sample_idx:sample_idx+24, 0]
pred_outflow = y_pred_real[sample_idx:sample_idx+24, 1]

# ===================== 绘图（真实单车数量） =====================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

plt.figure(figsize=(16, 10))

plt.subplot(2, 1, 1)
plt.plot(true_inflow, label='真实 Inflow（取车）', color='#1f77b4', linewidth=2)
plt.plot(pred_inflow, label='预测 Inflow', color='#ff7f0e', linewidth=2, linestyle='--')
plt.title(f"24小时 取车需求(Inflow) 真实值对比 | 片段idx={sample_idx}", fontsize=14)
plt.ylabel("真实取车数量", fontsize=12)
plt.xticks(np.arange(0, 24, 2), labels=[f"{h}:00" for h in range(0, 24, 2)])
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 1, 2)
plt.plot(true_outflow, label='真实 Outflow（还车）', color='#2ca02c', linewidth=2)
plt.plot(pred_outflow, label='预测 Outflow', color='#d62728', linewidth=2, linestyle='--')
plt.title("24小时 还车需求(Outflow) 真实值对比", fontsize=14)
plt.xlabel("时间", fontsize=12)
plt.ylabel("真实还车数量", fontsize=12)
plt.xticks(np.arange(0, 24, 2), labels=[f"{h}:00" for h in range(0, 24, 2)])
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()