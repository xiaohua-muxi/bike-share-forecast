import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from models.mmoe_am_bilstm import MMoE_AM_BiLSTM
import os
import joblib  # 新增：加载scaler需要

# ===================== 配置项（与训练脚本一致） =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HIDDEN_DIM = 64
NUM_EXPERTS = 4
INPUT_DIM = 11
# 路径配置
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models", "mmoe_am_bilstm_best.pth")


# ===================== 核心函数（贴合数据处理的归一化逻辑） =====================
def load_minmax_scaler():
    """加载数据处理阶段保存的scaler（严格契合归一化逻辑）"""
    print("🔄 加载数据处理阶段保存的MinMaxScaler...")
    scaler_path = os.path.join(DATA_DIR, "minmax_scaler.pkl")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"未找到scaler文件：{scaler_path}\n"
            "请先运行数据处理脚本（preprocess_bike_data_fixed）生成该文件！"
        )

    # 加载拟合好的scaler（和数据处理阶段完全一致）
    scaler = joblib.load(scaler_path)

    # NUM_COLS_FULL中inflow=9, outflow=10（和数据处理脚本对齐）
    inflow_idx = 9
    outflow_idx = 10
    scaler_min = scaler.data_min_[[inflow_idx, outflow_idx]]
    scaler_max = scaler.data_max_[[inflow_idx, outflow_idx]]

    print(f"✅ Scaler加载完成（契合数据处理逻辑）：")
    print(f"  inflow：min={scaler_min[0]:.2f}, max={scaler_max[0]:.2f}")
    print(f"  outflow：min={scaler_min[1]:.2f}, max={scaler_max[1]:.2f}")
    return scaler_min, scaler_max


def inverse_minmax_normalize(y_norm, scaler_min, scaler_max):
    """
    反归一化：仅对inflow/outflow（2列）处理，契合数据处理逻辑
    y_norm：shape=(样本数, 2) → 仅包含inflow/outflow的归一化值
    """
    # 防止除0（极端情况，避免除以0报错）
    range_vals = scaler_max - scaler_min
    range_vals[range_vals == 0] = 1e-8

    # 反归一化核心公式（和MinMaxScaler.inverse_transform完全一致）
    y_original = y_norm * range_vals + scaler_min
    return y_original


def load_model_and_predict():
    """加载最优模型，对测试集预测并反归一化"""
    # 1. 加载测试集数据
    print("📊 加载测试集数据...")
    X_test = np.load(os.path.join(DATA_DIR, "X_test_seq.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test_seq.npy"))

    X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).to(DEVICE)
    print(f"✅ 测试集加载完成：X_test={X_test.shape}, y_test={y_test.shape}")

    # 2. 加载数据处理阶段保存的scaler（核心修改）
    scaler_min, scaler_max = load_minmax_scaler()

    # 3. 加载最优模型
    print(f"🔧 加载最优模型：{MODEL_SAVE_PATH}...")
    model = MMoE_AM_BiLSTM(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_experts=NUM_EXPERTS
    ).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, weights_only=True))
    model.eval()
    print("✅ 模型加载完成，进入评估模式")

    # 4. 批量预测
    print("🚀 开始测试集预测...")
    y_pred_list = []
    batch_size = 256
    with torch.no_grad():
        for i in range(0, len(X_test_tensor), batch_size):
            batch_x = X_test_tensor[i:i + batch_size]
            batch_pred = model(batch_x)
            # batch_pred = torch.clamp(batch_pred, min=0.0)
            y_pred_list.append(batch_pred.cpu().numpy())

    y_pred_norm = np.concatenate(y_pred_list, axis=0)
    y_test_norm = y_test_tensor.cpu().numpy()

    # 5. 反归一化（维度匹配，逻辑一致）
    print("🔄 对预测值/真实值反归一化...")
    y_pred_original = inverse_minmax_normalize(y_pred_norm, scaler_min, scaler_max)
    y_test_original = inverse_minmax_normalize(y_test_norm, scaler_min, scaler_max)

    return y_test_original, y_pred_original


def calculate_paper_metrics(y_true, y_pred):
    """计算论文核心指标（逻辑不变，仅保证输入值准确）"""
    print("\n📈 计算论文核心评估指标...")
    metrics = {}
    for idx, task in enumerate(["inflow（取车需求）", "outflow（还车需求）"]):
        y_true_task = y_true[:, idx]
        y_pred_task = y_pred[:, idx]

        r2 = r2_score(y_true_task, y_pred_task)
        rmse = np.sqrt(mean_squared_error(y_true_task, y_pred_task))
        mae = mean_absolute_error(y_true_task, y_pred_task)

        metrics[task] = {
            "R²": round(r2, 4),
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4)
        }
        print(f"\n{task}：")
        print(f"  R² = {r2:.4f}（论文最优值≈0.92）")
        print(f"  RMSE = {rmse:.4f}（论文最优值≈7.48）")
        print(f"  MAE = {mae:.4f}（论文最优值≈4.69）")

    # 平均指标
    avg_r2 = (metrics["inflow（取车需求）"]["R²"] + metrics["outflow（还车需求）"]["R²"]) / 2
    avg_rmse = (metrics["inflow（取车需求）"]["RMSE"] + metrics["outflow（还车需求）"]["RMSE"]) / 2
    avg_mae = (metrics["inflow（取车需求）"]["MAE"] + metrics["outflow（还车需求）"]["MAE"]) / 2
    print(f"\n📊 平均指标（对齐论文对比逻辑）：")
    print(f"  平均R² = {avg_r2:.4f}")
    print(f"  平均RMSE = {avg_rmse:.4f}")
    print(f"  平均MAE = {avg_mae:.4f}")

    # 论文风格对比表
    print("\n📋 与论文模型性能对比（参考论文表1/表2）：")
    compare_df = pd.DataFrame({
        "指标": ["R²", "RMSE", "MAE"],
        "你的模型（inflow）": [metrics["inflow（取车需求）"][m] for m in ["R²", "RMSE", "MAE"]],
        "你的模型（outflow）": [metrics["outflow（还车需求）"][m] for m in ["R²", "RMSE", "MAE"]],
        "论文MMoE-AM-BiLSTM（参考值）": [0.92, 7.48, 4.69]
    })
    print(compare_df.round(4))

    return metrics


# ===================== 主函数 =====================
if __name__ == "__main__":
    try:
        y_true, y_pred = load_model_and_predict()
        calculate_paper_metrics(y_true, y_pred)
        print("\n🎉 验证环节完成！所有指标均基于真实归一化逻辑计算～")
    except Exception as e:
        print(f"\n❌ 验证失败：{str(e)}")
        raise