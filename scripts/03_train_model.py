import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from tqdm import tqdm
import os
from models.mmoe_am_bilstm import MMoE_AM_BiLSTM


# # ===================== 配置项（仅修正路径拼接，参数不变） =====================
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# BATCH_SIZE = 32  # 暂不优化，保持原值
# EPOCHS = 50      # 暂不优化，保持原值
# LR = 0.005       # 暂不优化，保持原值
# HIDDEN_DIM = 64  # 暂不优化，保持原值
# NUM_EXPERTS = 4  # 暂不优化，保持原值
# # 数据路径（修正路径拼接，兼容跨平台）
# DATA_DIR = r"E:\d2l-zh\bike_share_forecast\data"
# MODEL_SAVE_PATH = os.path.join(DATA_DIR, "..", "models", "mmoe_am_bilstm_best.pth")
#
#
# # ===================== 加载数据（仅修正Shuffle，逻辑不变） =====================
# def load_data():
#     print("加载训练/测试集...")
#     X_train = np.load(os.path.join(DATA_DIR, "X_train_seq.npy"))
#     y_train = np.load(os.path.join(DATA_DIR, "y_train_seq.npy"))
#     X_test = np.load(os.path.join(DATA_DIR, "X_test_seq.npy"))
#     y_test = np.load(os.path.join(DATA_DIR, "y_test_seq.npy"))
#
#     # 转换为Tensor
#     X_train = torch.tensor(X_train, dtype=torch.float32)
#     y_train = torch.tensor(y_train, dtype=torch.float32)
#     X_test = torch.tensor(X_test, dtype=torch.float32)
#     y_test = torch.tensor(y_test, dtype=torch.float32)
#
#     # 修正：时序数据禁止Shuffle
#     train_dataset = TensorDataset(X_train, y_train)
#     test_dataset = TensorDataset(X_test, y_test)
#     train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
#     test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
#
#     print(f"数据加载完成：")
#     print(f"  训练集：X={X_train.shape}, y={y_train.shape}")
#     print(f"  测试集：X={X_test.shape}, y={y_test.shape}")
#     print(f"  设备：{DEVICE}")
#     return train_loader, test_loader, X_train.shape[-1]  # input_dim=11
#
#
# # ===================== 训练逻辑（仅修正调度器参数，无优化） =====================
# def train_model(train_loader, test_loader, input_dim):
#     # 初始化模型
#     model = MMoE_AM_BiLSTM(
#         input_dim=input_dim,
#         hidden_dim=HIDDEN_DIM,
#         num_experts=NUM_EXPERTS
#     ).to(DEVICE)
#
#     # 损失函数+优化器（保持原值）
#     criterion = nn.MSELoss()
#     optimizer = optim.Adam(model.parameters(), lr=LR)
#     # 修正：显式指定mode参数，避免警告
#     scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=8, factor=0.8)
#
#     best_test_loss = float('inf')
#     print("\n开始训练...")
#
#     for epoch in range(EPOCHS):
#         # 训练阶段
#         model.train()
#         train_loss = 0.0
#         pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")
#         for batch_x, batch_y in pbar:
#             batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
#             optimizer.zero_grad()
#             outputs = model(batch_x)
#             # loss = criterion(outputs, batch_y)  # 联合损失（保持原值）
#             inflow_pred = outputs[:, 0:1]
#             outflow_pred = outputs[:, 1:2]
#             inflow_true = batch_y[:, 0:1]
#             outflow_true = batch_y[:, 1:2]
#             loss = criterion(inflow_pred, inflow_true) + criterion(outflow_pred, outflow_true)
#             loss.backward()
#             optimizer.step()
#             train_loss += loss.item() * batch_x.size(0)
#             pbar.set_postfix(train_loss=loss.item())
#
#         avg_train_loss = train_loss / len(train_loader.dataset)
#
#         # 验证阶段
#         model.eval()
#         test_loss = 0.0
#         with torch.no_grad():
#             for batch_x, batch_y in test_loader:
#                 batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
#                 outputs = model(batch_x)
#                 # loss = criterion(outputs, batch_y)
#                 inflow_pred = outputs[:, 0:1]
#                 outflow_pred = outputs[:, 1:2]
#                 inflow_true = batch_y[:, 0:1]
#                 outflow_true = batch_y[:, 1:2]
#                 loss = criterion(inflow_pred, inflow_true) + criterion(outflow_pred, outflow_true)
#                 test_loss += loss.item() * batch_x.size(0)
#
#         avg_test_loss = test_loss / len(test_loader.dataset)
#         scheduler.step(avg_test_loss)  # 保持原值
#
#         # 保存最优模型（保持原值）
#         if avg_test_loss < best_test_loss:
#             best_test_loss = avg_test_loss
#             torch.save(model.state_dict(), MODEL_SAVE_PATH)
#             print(f"  🌟 保存最优模型（验证损失：{avg_test_loss:.4f}）")
#
#         print(f"Epoch {epoch + 1} | 训练损失：{avg_train_loss:.4f} | 验证损失：{avg_test_loss:.4f}")
#
#     print("\n训练完成！最优模型已保存至：", MODEL_SAVE_PATH)
#     return model
#
#
# # ===================== 主函数（无修改） =====================
# if __name__ == "__main__":
#     train_loader, test_loader, input_dim = load_data()
#     train_model(train_loader, test_loader, input_dim)

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import logging
torch.backends.cudnn.benchmark = True

# ===================== 日志配置（自动保存到 train.log） =====================
logging.basicConfig(
    filename="train.log",
    filemode="a",
    format="%(asctime)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO
)

# ===================== 配置项（仅修正路径拼接，参数不变） =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
EPOCHS = 60
LR = 0.001
HIDDEN_DIM = 64
NUM_EXPERTS = 4

DATA_DIR = r"E:\d2l-zh\bike_share_forecast\data"
MODEL_SAVE_PATH = os.path.join(DATA_DIR, "..", "models", "mmoe_am_bilstm_best.pth")


# ===================== 加载数据 =====================
def load_data():
    print("=" * 60)
    print("加载训练/测试集...")
    X_train = np.load(os.path.join(DATA_DIR, "X_train_seq.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train_seq.npy"))
    X_test = np.load(os.path.join(DATA_DIR, "X_test_seq.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test_seq.npy"))

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False,num_workers=2,pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,num_workers=2,pin_memory=True)

    print("数据加载完成：")
    print(f"  训练集：X={X_train.shape}, y={y_train.shape}")
    print(f"  测试集：X={X_test.shape}, y={y_test.shape}")
    print(f"  运行设备：{DEVICE}")
    print("=" * 60)
    return train_loader, test_loader, X_train.shape[-1]


# ===================== 训练逻辑 =====================
def train_model(train_loader, test_loader, input_dim):

    # 原版（0.3左右）
    # from models.mmoe_am_bilstm import MMoE_AM_BiLSTM
    #
    # model = MMoE_AM_BiLSTM(
    #     input_dim=input_dim,
    #     hidden_dim=HIDDEN_DIM,
    #     num_experts=NUM_EXPERTS
    # ).to(DEVICE)

    # 简单版（0.25左右）
    from models.simple_lstm import SimpleBiTaskLSTM

    model = SimpleBiTaskLSTM(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM  # 你原来的参数，完全兼容
    ).to(DEVICE)

    # 原架构修改版(0.32左右)
    # from models.mmoe_am_bilstm_2 import MMoE_AM_BiLSTM_Improved
    #
    # model = MMoE_AM_BiLSTM_Improved(
    #     input_dim=input_dim,
    #     hidden_dim=HIDDEN_DIM,
    #     num_experts=NUM_EXPERTS
    # ).to(DEVICE)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.8)

    best_test_loss = float('inf')
    print("\n开始训练...\n")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}", ncols=100, mininterval=0.5)

        for batch_x, batch_y in pbar:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(batch_x)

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
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                outputs = model(batch_x)

                inflow_pred = outputs[:, 0:1]
                outflow_pred = outputs[:, 1:2]
                inflow_true = batch_y[:, 0:1]
                outflow_true = batch_y[:, 1:2]

                loss = criterion(inflow_pred, inflow_true) + criterion(outflow_pred, outflow_true)
                test_loss += loss.item() * batch_x.size(0)

        avg_test_loss = test_loss / len(test_loader.dataset)
        scheduler.step(avg_test_loss)

        # 输出（干净、不混乱）
        log_msg = f"Epoch {epoch + 1:2d} | 训练损失：{avg_train_loss:.6f} | 验证损失：{avg_test_loss:.6f}"
        print("\r" + log_msg)

        # 写入日志文件
        logging.info(log_msg)

        # 保存最优模型
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            save_msg = f"*** 保存最优模型 | 验证损失：{avg_test_loss:.6f}"
            print(save_msg)
            logging.info(save_msg)

    print("\n*** 训练完成！最优模型已保存至：", MODEL_SAVE_PATH)
    return model


# ===================== 主函数 =====================
if __name__ == "__main__":
    train_loader, test_loader, input_dim = load_data()
    train_model(train_loader, test_loader, input_dim)

