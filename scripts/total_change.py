import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import logging
from sklearn.metrics import r2_score
import joblib

torch.backends.cudnn.benchmark = True

# ===================== 日志配置 =====================
import logging
import sys

# 创建文件处理器，指定 UTF-8 编码
file_handler = logging.FileHandler("train.log", mode="a", encoding="utf-8")
file_handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))

# 创建控制台处理器（可选，用于输出到终端）
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))

# 配置 root logger
logging.basicConfig(level=logging.INFO, handlers=[file_handler, console_handler])
# ===================== 配置项 =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
EPOCHS = 30
LR = 0.002
HIDDEN_DIM = 128
# EMBEDDING_DIM = 16        # 站点 Embedding 维度
EMBEDDING_DIM = 24

DATA_DIR = r"E:\d2l-zh\bike_share_forecast\data"
MODEL_SAVE_PATH = os.path.join(DATA_DIR, "..", "models", "best_lstm_with_embedding.pth")

# ===================== 加载数据（包含站点ID） =====================
def load_data():
    print("=" * 60)
    print("加载训练/测试集...")
    X_train = np.load(os.path.join(DATA_DIR, "X_train_seq.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train_seq.npy"))
    X_test  = np.load(os.path.join(DATA_DIR, "X_test_seq.npy"))
    y_test  = np.load(os.path.join(DATA_DIR, "y_test_seq.npy"))
    sid_train = np.load(os.path.join(DATA_DIR, "sid_train_seq.npy"))
    sid_test  = np.load(os.path.join(DATA_DIR, "sid_test_seq.npy"))

    # 加载 y 的归一化器（用于反归一化计算 R²）
    scaler_y = joblib.load(os.path.join(DATA_DIR, "scaler_y.pkl"))

    # 读取站点总数
    with open(os.path.join(DATA_DIR, "num_stations.txt"), "r") as f:
        num_stations = int(f.read().strip())

    # 转换为 tensor
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_test  = torch.tensor(X_test, dtype=torch.float32)
    y_test  = torch.tensor(y_test, dtype=torch.float32)
    sid_train = torch.tensor(sid_train, dtype=torch.long)
    sid_test  = torch.tensor(sid_test, dtype=torch.long)

    # 创建 Dataset（包含 sid）
    train_dataset = TensorDataset(X_train, y_train, sid_train)
    test_dataset  = TensorDataset(X_test, y_test, sid_test)

    # 训练集 shuffle=True 非常重要
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    print("数据加载完成：")
    print(f"  训练集：X={X_train.shape}, y={y_train.shape}, sid={sid_train.shape}")
    print(f"  测试集：X={X_test.shape}, y={y_test.shape}, sid={sid_test.shape}")
    print(f"  站点数量：{num_stations}")
    print(f"  运行设备：{DEVICE}")
    print("=" * 60)
    return train_loader, test_loader, X_train.shape[-1], num_stations, scaler_y

# ===================== 计算 R²（反归一化后） =====================
def compute_r2(model, data_loader, scaler_y, device):
    model.eval()
    all_pred = []
    all_true = []
    with torch.no_grad():
        for batch_x, batch_y, batch_sid in data_loader:
            batch_x, batch_sid = batch_x.to(device), batch_sid.to(device)
            outputs = model(batch_x, batch_sid)
            pred = outputs.cpu().numpy()
            true = batch_y.cpu().numpy()
            all_pred.append(pred)
            all_true.append(true)
    all_pred = np.concatenate(all_pred, axis=0)
    all_true = np.concatenate(all_true, axis=0)
    # 反归一化
    all_pred = scaler_y.inverse_transform(all_pred)
    all_true = scaler_y.inverse_transform(all_true)
    # 分别计算 inflow 和 outflow 的 R²
    r2_in = r2_score(all_true[:, 0], all_pred[:, 0])
    r2_out = r2_score(all_true[:, 1], all_pred[:, 1])
    return r2_in, r2_out

# # ===================== 训练逻辑 =====================
# def train_model(train_loader, test_loader, input_dim, num_stations, scaler_y):
#     # 导入带 Embedding 的模型
#     from models.total_change import SimpleBiTaskLSTMWithEmbedding
#
#     model = SimpleBiTaskLSTMWithEmbedding(
#         num_stations=num_stations,
#         embedding_dim=EMBEDDING_DIM,
#         input_dim=input_dim,      # 应该是 15
#         hidden_dim=HIDDEN_DIM
#     ).to(DEVICE)
#
#     # 使用 SmoothL1Loss (Huber) 对异常值更鲁棒
#     criterion = nn.SmoothL1Loss()
#     optimizer = optim.Adam(model.parameters(), lr=LR)
#     scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.7)
#     # 验证后调用 scheduler.step(avg_test_loss)
#
#     best_test_loss = float('inf')
#     print("\n开始训练...\n")
#
#     for epoch in range(EPOCHS):
#         model.train()
#         train_loss = 0.0
#         pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", ncols=100, mininterval=0.5)
#
#         for batch_x, batch_y, batch_sid in pbar:
#             batch_x, batch_y, batch_sid = batch_x.to(DEVICE), batch_y.to(DEVICE), batch_sid.to(DEVICE)
#             optimizer.zero_grad()
#             outputs = model(batch_x, batch_sid)
#
#             inflow_pred = outputs[:, 0:1]
#             outflow_pred = outputs[:, 1:2]
#             inflow_true = batch_y[:, 0:1]
#             outflow_true = batch_y[:, 1:2]
#
#             loss = criterion(inflow_pred, inflow_true) + criterion(outflow_pred, outflow_true)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#
#             train_loss += loss.item() * batch_x.size(0)
#             pbar.set_postfix({"loss": f"{loss.item():.6f}"})
#
#         avg_train_loss = train_loss / len(train_loader.dataset)
#
#         # 验证
#         model.eval()
#         test_loss = 0.0
#         with torch.no_grad():
#             for batch_x, batch_y, batch_sid in test_loader:
#                 batch_x, batch_y, batch_sid = batch_x.to(DEVICE), batch_y.to(DEVICE), batch_sid.to(DEVICE)
#                 outputs = model(batch_x, batch_sid)
#                 inflow_pred = outputs[:, 0:1]
#                 outflow_pred = outputs[:, 1:2]
#                 inflow_true = batch_y[:, 0:1]
#                 outflow_true = batch_y[:, 1:2]
#                 loss = criterion(inflow_pred, inflow_true) + criterion(outflow_pred, outflow_true)
#                 test_loss += loss.item() * batch_x.size(0)
#
#         avg_test_loss = test_loss / len(test_loader.dataset)
#         scheduler.step(avg_test_loss)
#
#         log_msg = f"Epoch {epoch+1:2d} | 训练损失：{avg_train_loss:.6f} | 验证损失：{avg_test_loss:.6f}"
#         print("\r" + log_msg)
#         logging.info(log_msg)
#
#         # 保存最优模型，并计算 R²
#         if avg_test_loss < best_test_loss:
#             best_test_loss = avg_test_loss
#             torch.save(model.state_dict(), MODEL_SAVE_PATH)
#             # 计算并打印 R²
#             r2_in, r2_out = compute_r2(model, test_loader, scaler_y, DEVICE)
#             save_msg = (f"*** 保存最优模型 | 验证损失：{avg_test_loss:.6f}\n"
#                         f"    R²(inflow) = {r2_in:.4f} | R²(outflow) = {r2_out:.4f}")
#             print("\n" + save_msg)
#             logging.info(save_msg)
#
#     print("\n*** 训练完成！最优模型已保存至：", MODEL_SAVE_PATH)
#     return model


# ===================== 训练逻辑（已适配 MMoE_AM_BiLSTM_Emb） =====================
def train_model(train_loader, test_loader, input_dim, num_stations, scaler_y):
    # ===================== 【修改 1】导入新模型 =====================
    from models.total_change_2 import MMoE_AM_BiLSTM_Emb

    # ===================== 【修改 2】初始化新模型 =====================
    # model = MMoE_AM_BiLSTM_Emb(
    #     num_stations=num_stations,
    #     embedding_dim=EMBEDDING_DIM,
    #     input_dim=input_dim,  # 15 维，自动匹配
    #     hidden_dim=HIDDEN_DIM,
    #     num_experts=4  # MMoE 专家数
    # ).to(DEVICE)
    model = MMoE_AM_BiLSTM_Emb(
        num_stations=num_stations,
        embedding_dim=EMBEDDING_DIM,
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        num_experts=6  # 从4改为6
    ).to(DEVICE)

    # 使用 SmoothL1Loss (Huber) 对异常值更鲁棒
    criterion = nn.SmoothL1Loss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.7)

    best_test_loss = float('inf')
    print("\n开始训练...\n")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}", ncols=100, mininterval=0.5)

        for batch_x, batch_y, batch_sid in pbar:
            batch_x, batch_y, batch_sid = batch_x.to(DEVICE), batch_y.to(DEVICE), batch_sid.to(DEVICE)
            optimizer.zero_grad()

            # ===================== 【这里完全不用改！】 =====================
            # 新模型 forward(x, sid) 正好匹配你的调用方式
            outputs = model(batch_x, batch_sid)

            inflow_pred = outputs[:, 0:1]
            outflow_pred = outputs[:, 1:2]
            inflow_true = batch_y[:, 0:1]
            outflow_true = batch_y[:, 1:2]

            loss = criterion(inflow_pred, inflow_true) + criterion(outflow_pred, outflow_true)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * batch_x.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.6f}"})

        avg_train_loss = train_loss / len(train_loader.dataset)

        # 验证
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y, batch_sid in test_loader:
                batch_x, batch_y, batch_sid = batch_x.to(DEVICE), batch_y.to(DEVICE), batch_sid.to(DEVICE)
                outputs = model(batch_x, batch_sid)
                inflow_pred = outputs[:, 0:1]
                outflow_pred = outputs[:, 1:2]
                inflow_true = batch_y[:, 0:1]
                outflow_true = batch_y[:, 1:2]
                loss = criterion(inflow_pred, inflow_true) + criterion(outflow_pred, outflow_true)
                test_loss += loss.item() * batch_x.size(0)

        avg_test_loss = test_loss / len(test_loader.dataset)
        scheduler.step(avg_test_loss)

        log_msg = f"Epoch {epoch + 1:2d} | 训练损失：{avg_train_loss:.6f} | 验证损失：{avg_test_loss:.6f}"
        print("\r" + log_msg)
        logging.info(log_msg)

        # 保存最优模型，并计算 R²
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            # 计算并打印 R²
            r2_in, r2_out = compute_r2(model, test_loader, scaler_y, DEVICE)
            save_msg = (f"*** 保存最优模型 | 验证损失：{avg_test_loss:.6f}\n"
                        f"    R²(inflow) = {r2_in:.4f} | R²(outflow) = {r2_out:.4f}")
            print("\n" + save_msg)
            logging.info(save_msg)

    print("\n*** 训练完成！最优模型已保存至：", MODEL_SAVE_PATH)
    return model

# ===================== 主函数 =====================
if __name__ == "__main__":
    train_loader, test_loader, input_dim, num_stations, scaler_y = load_data()
    train_model(train_loader, test_loader, input_dim, num_stations, scaler_y)