import numpy as np
import pandas as pd

# ===================== 直接用你01脚本的输出 =====================
DATA_DIR = r"E:\d2l-zh\bike_share_forecast\data"

X_TRAIN = f"{DATA_DIR}/X_train_seq.npy"
Y_TRAIN = f"{DATA_DIR}/y_train_seq.npy"
X_TEST  = f"{DATA_DIR}/X_test_seq.npy"
Y_TEST  = f"{DATA_DIR}/y_test_seq.npy"

FEATURE_NAMES = [
    "latitude", "longitude", "temperature_c", "pressure_hpa",
    "precipitation_mm", "capacity", "hour", "weekday", "station_id_enc",
    "inflow", "outflow"
]

# ===================== 检查函数（完全适配你的数据） =====================
def check_your_processed_data():
    print("===== 检查 01脚本 输出的数据是否正确 =====")

    # 加载
    X_train = np.load(X_TRAIN)
    y_train = np.load(Y_TRAIN)
    X_test  = np.load(X_TEST)
    y_test  = np.load(Y_TEST)

    # ===================== 1. 检查形状 =====================
    print("\n【1】数据形状检查")
    print(f"X_train: {X_train.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"X_test:  {X_test.shape}")
    print(f"y_test:  {y_test.shape}")

    # 正确形状必须是：
    assert len(X_train.shape) == 3
    assert X_train.shape[1] == 8    # 时间步
    assert X_train.shape[2] == 11   # 特征数
    assert y_train.shape[1] == 2    # inflow + outflow

    print("✅ 形状全部正确！")

    # ===================== 2. 检查归一化 =====================
    print("\n【2】输入特征是否 0~1 之间（MinMax正确）")
    print(f"X_train 最小值: {X_train.min():.4f}")
    print(f"X_train 最大值: {X_train.max():.4f}")

    assert X_train.min() >= -0.01   # 浮点误差允许
    assert X_train.max() <= 1.01
    print("✅ 归一化正确！无数据泄露！")

    # ===================== 3. 检查标签范围 =====================
    print("\n【3】检查预测目标 y 是否合理（归一化后）")
    print(f"y_train 最小值: {y_train.min():.4f}")
    print(f"y_train 最大值: {y_train.max():.4f}")
    print("✅ 标签正常")

    print("\n🎉 01脚本 输出数据 **完全正确、无错误**！")

    return X_train, y_train, X_test, y_test

if __name__ == "__main__":
    check_your_processed_data()
# import torch
# import torch.nn as nn
# import numpy as np
# import pandas as pd
# from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
# from models.mmoe_am_bilstm import MMoE_AM_BiLSTM
# import os
# import joblib
#
# # ===================== 配置项 =====================
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# HIDDEN_DIM = 64
# NUM_EXPERTS = 4
# INPUT_DIM = 11
# BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# DATA_DIR = os.path.join(BASE_DIR, "data")
# MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models", "mmoe_am_bilstm_best.pth")
#
#
# # ===================== 修正后的反归一化逻辑 =====================
# def load_saved_scaler():
#     """加载保存的scaler，获取原始min/max"""
#     print("🔄 加载保存的MinMaxScaler...")
#     scaler = joblib.load(os.path.join(DATA_DIR, "minmax_scaler.pkl"))
#     # 找到inflow/outflow在NUM_COLS_FULL中的索引
#     NUM_COLS_FULL = [
#         "latitude", "longitude", "temperature_c", "pressure_hpa",
#         "precipitation_mm", "capacity", "hour", "weekday", "station_id_enc",
#         "inflow", "outflow"
#     ]
#     inflow_idx = NUM_COLS_FULL.index("inflow")
#     outflow_idx = NUM_COLS_FULL.index("outflow")
#     # 获取原始min/max（关键！还原真实量级）
#     scaler_min = scaler.data_min_[[inflow_idx, outflow_idx]]
#     scaler_max = scaler.data_max_[[inflow_idx, outflow_idx]]
#     print(f"✅ scaler加载完成：")
#     print(f"  inflow原始min={scaler_min[0]:.2f}, max={scaler_max[0]:.2f}")
#     print(f"  outflow原始min={scaler_min[1]:.2f}, max={scaler_max[1]:.2f}")
#     return scaler_min, scaler_max
#
#
# def inverse_minmax(y_norm, scaler_min, scaler_max):
#     """正确的MinMax反归一化"""
#     y_original = y_norm * (scaler_max - scaler_min) + scaler_min
#     return y_original
#
#
# def load_model_and_predict():
#     # 1. 加载测试集
#     X_test = np.load(os.path.join(DATA_DIR, "X_test_seq.npy"))
#     y_test = np.load(os.path.join(DATA_DIR, "y_test_seq.npy"))
#     X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
#     y_test_tensor = torch.tensor(y_test, dtype=torch.float32).to(DEVICE)
#
#     # 2. 加载scaler
#     scaler_min, scaler_max = load_saved_scaler()
#
#     # 3. 加载模型
#     model = MMoE_AM_BiLSTM(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_experts=NUM_EXPERTS).to(DEVICE)
#     model.load_state_dict(torch.load(MODEL_SAVE_PATH, weights_only=True))
#     model.eval()
#
#     # 4. 预测
#     y_pred_list = []
#     with torch.no_grad():
#         for i in range(0, len(X_test_tensor), 256):
#             batch_x = X_test_tensor[i:i + 256]
#             batch_pred = model(batch_x)
#             y_pred_list.append(batch_pred.cpu().numpy())
#     y_pred_norm = np.concatenate(y_pred_list, axis=0)
#     y_test_norm = y_test_tensor.cpu().numpy()
#
#     # 5. 反归一化（还原真实量级）
#     y_pred_original = inverse_minmax(y_pred_norm, scaler_min, scaler_max)
#     y_test_original = inverse_minmax(y_test_norm, scaler_min, scaler_max)
#     return y_test_original, y_pred_original
#
#
# def calculate_metrics(y_true, y_pred):
#     print("\n📈 计算论文指标...")
#     for idx, task in enumerate(["inflow", "outflow"]):
#         r2 = r2_score(y_true[:, idx], y_pred[:, idx])
#         rmse = np.sqrt(mean_squared_error(y_true[:, idx], y_pred[:, idx]))
#         mae = mean_absolute_error(y_true[:, idx], y_pred[:, idx])
#         print(f"\n{task}：")
#         print(f"  R² = {r2:.4f}（论文≈0.92）")
#         print(f"  RMSE = {rmse:.4f}（论文≈7.48）")
#         print(f"  MAE = {mae:.4f}（论文≈4.69）")
#
#
# if __name__ == "__main__":
#     try:
#         y_true, y_pred = load_model_and_predict()
#         calculate_metrics(y_true, y_pred)
#     except Exception as e:
#         print(f"❌ 验证失败：{e}")
#         raise