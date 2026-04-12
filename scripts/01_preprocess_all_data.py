import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from pathlib import Path
import warnings
import joblib  # 新增：保存scaler

warnings.filterwarnings('ignore')

# ===================== 全局配置 =====================
DATA_DIR = Path(r"E:\d2l-zh\bike_share_forecast\data")
SEQ_LEN = 8
DATE_FORMAT = "%Y-%m-%d %H"
REQUIRED_COLUMNS = [
    "date_hour", "station_id", "inflow", "outflow",
    "latitude", "longitude", "temperature_c", "pressure_hpa",
    "precipitation_mm", "capacity"
]
NUM_COLS_FULL = [
    "latitude", "longitude", "temperature_c", "pressure_hpa",
    "precipitation_mm", "capacity", "hour", "weekday", "station_id_enc",
    "inflow", "outflow"
]


# ===================== 工具函数（复用原逻辑） =====================
def print_debug_info(msg, level="INFO"):
    print(f"[{level}] {msg}")


def check_file_exists(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在：{file_path}")
    print_debug_info(f"✅ 找到文件：{file_path.name}")


def check_columns(df, file_name):
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"文件 {file_name} 缺失列：{missing_cols}")
    print_debug_info(f"✅ {file_name} 列检查通过")


def check_date_format(df, file_name):
    df["date_hour"] = pd.to_datetime(df["date_hour"], format=DATE_FORMAT, errors="coerce")
    na_date_rows = df["date_hour"].isna().sum()
    if na_date_rows > 0:
        print_debug_info(f"⚠️ {file_name} 有{na_date_rows}行日期错误，已移除", level="WARNING")
        df = df.dropna(subset=["date_hour"])
    return df


def check_missing_values(df, file_name):
    missing_stats = df.isna().sum()
    missing_cols = missing_stats[missing_stats > 0].to_dict()
    if missing_cols:
        print_debug_info(f"⚠️ {file_name} 存在空值：{missing_cols}", level="WARNING")
        raw_num_cols = ["inflow", "outflow", "latitude", "longitude", "temperature_c", "pressure_hpa",
                        "precipitation_mm", "capacity"]
        for col in raw_num_cols:
            if col in missing_cols:
                df[col] = df[col].fillna(df[col].mean())
        if "station_id" in missing_cols:
            df = df.dropna(subset=["station_id"])
    return df


def load_and_merge_all_csv():
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"未找到CSV文件")
    print_debug_info(f"📁 找到{len(csv_files)}个CSV文件")
    dfs = []
    for csv_file in csv_files:
        print_debug_info(f"\n===== 处理文件：{csv_file.name} =====")
        check_file_exists(csv_file)
        df = pd.read_csv(csv_file, sep=",")
        check_columns(df, csv_file.name)
        df = check_date_format(df, csv_file.name)
        df = check_missing_values(df, csv_file.name)
        dfs.append(df)
    merged_df = pd.concat(dfs, ignore_index=True)
    merged_df = merged_df.sort_values(["date_hour", "station_id"])
    print_debug_info(f"\n📊 合并后数据：{merged_df.shape}")
    return merged_df


# ===================== 修正后的核心逻辑 =====================
def preprocess_bike_data_fixed(merged_df):
    """修正：先拆分训练/测试，再归一化，保存scaler"""
    print_debug_info("\n===== 特征工程（仅构造特征，不归一化） =====")
    # 1. 构造特征（和原逻辑一致）
    merged_df["hour"] = merged_df["date_hour"].dt.hour
    merged_df["weekday"] = merged_df["date_hour"].dt.weekday
    merged_df["is_holiday"] = merged_df["weekday"].apply(lambda x: 1 if x >= 5 else 0)
    le = LabelEncoder()
    merged_df["station_id_enc"] = le.fit_transform(merged_df["station_id"])

    # 2. 按时间戳拆分训练/测试（关键！时序数据必须按时间拆分）
    print_debug_info("\n===== 按时间拆分训练/测试集 =====")
    split_time = merged_df["date_hour"].quantile(0.8)  # 前80%训练，后20%测试
    train_df = merged_df[merged_df["date_hour"] <= split_time].copy()
    test_df = merged_df[merged_df["date_hour"] > split_time].copy()
    print_debug_info(f"✅ 时间拆分点：{split_time}")
    print_debug_info(f"   - 训练集：{len(train_df)}行")
    print_debug_info(f"   - 测试集：{len(test_df)}行")

    # 3. 仅用训练集拟合scaler，分别归一化训练/测试集
    print_debug_info("\n===== 归一化（训练集fit，测试集transform） =====")
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_df[NUM_COLS_FULL] = scaler.fit_transform(train_df[NUM_COLS_FULL])
    test_df[NUM_COLS_FULL] = scaler.transform(test_df[NUM_COLS_FULL])  # 测试集仅transform，避免数据泄露

    # 4. 构造序列（按站点+时间）
    def build_sequences(df):
        X, y = [], []
        for station in df["station_id"].unique():
            s_df = df[df["station_id"] == station].sort_values("date_hour")
            if len(s_df) <= SEQ_LEN:
                continue
            features = s_df[NUM_COLS_FULL].values
            targets = s_df[["inflow", "outflow"]].values  # 归一化后的目标值
            for i in range(len(features) - SEQ_LEN):
                X.append(features[i:i + SEQ_LEN])
                y.append(targets[i + SEQ_LEN])
        return np.array(X), np.array(y)

    X_train, y_train = build_sequences(train_df)
    X_test, y_test = build_sequences(test_df)

    # 5. 保存数据+scaler+label encoder（关键！保存scaler）
    print_debug_info("\n===== 保存结果 =====")
    np.save(DATA_DIR / "X_train_seq.npy", X_train)
    np.save(DATA_DIR / "y_train_seq.npy", y_train)
    np.save(DATA_DIR / "X_test_seq.npy", X_test)
    np.save(DATA_DIR / "y_test_seq.npy", y_test)
    joblib.dump(scaler, DATA_DIR / "minmax_scaler.pkl")  # 保存scaler
    joblib.dump(le, DATA_DIR / "label_encoder.pkl")

    print_debug_info(f"✅ 保存完成：")
    print_debug_info(f"   - 训练集：X_train={X_train.shape}, y_train={y_train.shape}")
    print_debug_info(f"   - 测试集：X_test={X_test.shape}, y_test={y_test.shape}")
    print_debug_info(f"   - scaler保存路径：{DATA_DIR / 'minmax_scaler.pkl'}")
    return X_train, y_train, X_test, y_test, scaler, le


# # ===================== 修正后的核心逻辑 =====================
# def preprocess_bike_data_fixed(merged_df):
#     """修正：先拆分训练/测试，再归一化，保存scaler"""
#     print_debug_info("\n===== 特征工程（仅构造特征，不归一化） =====")
#     # 1. 构造特征（和原逻辑一致）
#     merged_df["hour"] = merged_df["date_hour"].dt.hour
#     merged_df["weekday"] = merged_df["date_hour"].dt.weekday
#     merged_df["is_holiday"] = merged_df["weekday"].apply(lambda x: 1 if x >= 5 else 0)
#     le = LabelEncoder()
#     merged_df["station_id_enc"] = le.fit_transform(merged_df["station_id"])
#
#     # ===================== 🎯 导出【归一化前真实数据】用于检查 =====================
#     print_debug_info("\n📌 正在导出 【归一化前真实数据】 用于检查时序/站点/流量...")
#     check_df = merged_df[
#         ["date_hour", "station_id", "inflow", "outflow", "latitude", "longitude",
#          "temperature_c", "pressure_hpa", "precipitation_mm", "capacity",
#          "hour", "weekday", "station_id_enc"]
#     ].copy()
#     check_df = check_df.sort_values(["station_id", "date_hour"]).reset_index(drop=True)
#     check_df.to_csv(DATA_DIR / "【检查用】归一化前完整数据.csv", index=False, encoding="utf-8-sig")
#     print_debug_info(f"✅ 已导出检查文件：{DATA_DIR / '【检查用】归一化前完整数据.csv'}")
#     print_debug_info(f"📊 该文件包含：真实时间、站点、真实inflow/outflow、所有原始特征")
#     # ============================================================================
#
#     # 2. 按时间戳拆分训练/测试（关键！时序数据必须按时间拆分）
#     print_debug_info("\n===== 按时间拆分训练/测试集 =====")
#     split_time = merged_df["date_hour"].quantile(0.8)  # 前80%训练，后20%测试
#     train_df = merged_df[merged_df["date_hour"] <= split_time].copy()
#     test_df = merged_df[merged_df["date_hour"] > split_time].copy()
#     print_debug_info(f"✅ 时间拆分点：{split_time}")
#     print_debug_info(f"   - 训练集：{len(train_df)}行")
#     print_debug_info(f"   - 测试集：{len(test_df)}行")
#
#     # 3. 仅用训练集拟合scaler，分别归一化训练/测试集
#     print_debug_info("\n===== 归一化（训练集fit，测试集transform） =====")
#     scaler = MinMaxScaler(feature_range=(0, 1))
#     train_df[NUM_COLS_FULL] = scaler.fit_transform(train_df[NUM_COLS_FULL])
#     test_df[NUM_COLS_FULL] = scaler.transform(test_df[NUM_COLS_FULL])  # 测试集仅transform，避免数据泄露
#
#     # 4. 构造序列（按站点+时间）
#     def build_sequences(df):
#         X, y = [], []
#         for station in df["station_id"].unique():
#             s_df = df[df["station_id"] == station].sort_values("date_hour")
#             if len(s_df) <= SEQ_LEN:
#                 continue
#             features = s_df[NUM_COLS_FULL].values
#             targets = s_df[["inflow", "outflow"]].values  # 归一化后的目标值
#             for i in range(len(features) - SEQ_LEN):
#                 X.append(features[i:i + SEQ_LEN])
#                 y.append(targets[i + SEQ_LEN])
#         return np.array(X), np.array(y)
#
#     X_train, y_train = build_sequences(train_df)
#     X_test, y_test = build_sequences(test_df)
#
#     # 5. 保存数据+scaler+label encoder（关键！保存scaler）
#     print_debug_info("\n===== 保存结果 =====")
#     np.save(DATA_DIR / "X_train_seq.npy", X_train)
#     np.save(DATA_DIR / "y_train_seq.npy", y_train)
#     np.save(DATA_DIR / "X_test_seq.npy", X_test)
#     np.save(DATA_DIR / "y_test_seq.npy", y_test)
#     joblib.dump(scaler, DATA_DIR / "minmax_scaler.pkl")  # 保存scaler
#     joblib.dump(le, DATA_DIR / "label_encoder.pkl")
#
#     print_debug_info(f"✅ 保存完成：")
#     print_debug_info(f"   - 训练集：X_train={X_train.shape}, y_train={y_train.shape}")
#     print_debug_info(f"   - 测试集：X_test={X_test.shape}, y_test={y_test.shape}")
#     print_debug_info(f"   - scaler保存路径：{DATA_DIR / 'minmax_scaler.pkl'}")
#     return X_train, y_train, X_test, y_test, scaler, le


# ===================== 主函数 =====================
if __name__ == "__main__":
    try:
        merged_df = load_and_merge_all_csv()
        X_train, y_train, X_test, y_test, scaler, le = preprocess_bike_data_fixed(merged_df)
        print_debug_info("\n🎉 数据处理完成！已修正归一化+拆分逻辑，保存scaler")
    except Exception as e:
        print_debug_info(f"\n❌ 处理失败：{str(e)}", level="ERROR")
        raise