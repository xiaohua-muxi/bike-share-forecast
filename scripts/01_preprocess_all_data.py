# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import MinMaxScaler, LabelEncoder
# from pathlib import Path
# import warnings
#
# warnings.filterwarnings('ignore')  # 屏蔽无关警告
#
# # ===================== 全局配置（适配你的路径和格式） =====================
# DATA_DIR = Path(r"E:\d2l-zh\bike_share_forecast\data")  # 你的数据根路径
# SEQ_LEN = 8  # 论文设置：前8小时预测下1小时
# DATE_FORMAT = "%Y-%m-%d %H"  # 预期的日期格式
# REQUIRED_COLUMNS = [  # 必须包含的列（缺失则报错）
#     "date_hour", "station_id", "inflow", "outflow",
#     "latitude", "longitude", "temperature_c", "pressure_hpa",
#     "precipitation_mm", "capacity"
# ]
#
# # 全局特征配置（统一所有函数的特征列表，避免遗漏）
# NUM_COLS_FULL = [
#     "latitude", "longitude", "temperature_c", "pressure_hpa",
#     "precipitation_mm", "capacity", "hour", "weekday", "station_id_enc",
#     "inflow", "outflow"  # 核心：包含历史车流量，共11个特征
# ]
#
#
# # ===================== 工具函数：调试打印 + 异常处理 =====================
# def print_debug_info(msg, level="INFO"):
#     """统一调试打印格式"""
#     print(f"[{level}] {msg}")
#
#
# def check_file_exists(file_path):
#     """检查文件是否存在"""
#     if not file_path.exists():
#         raise FileNotFoundError(f"文件不存在：{file_path}")
#     print_debug_info(f"✅ 找到文件：{file_path.name}")
#
#
# def check_columns(df, file_name):
#     """检查列是否完整"""
#     missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
#     if missing_cols:
#         raise ValueError(f"文件 {file_name} 缺失列：{missing_cols}")
#     print_debug_info(f"✅ {file_name} 列检查通过，共{len(df.columns)}列")
#
#
# def check_date_format(df, file_name):
#     """检查日期格式是否符合预期，捕获解析失败的行"""
#     try:
#         # 尝试解析日期，保留解析失败的行
#         df["date_hour"] = pd.to_datetime(
#             df["date_hour"],
#             format=DATE_FORMAT,
#             errors="coerce"  # 解析失败设为NaT
#         )
#         # 统计解析失败的行
#         na_date_rows = df["date_hour"].isna().sum()
#         if na_date_rows > 0:
#             print_debug_info(
#                 f"⚠️ {file_name} 有{na_date_rows}行日期格式错误，行号：{df[df['date_hour'].isna()].index.tolist()}",
#                 level="WARNING")
#             # 移除日期解析失败的行
#             df = df.dropna(subset=["date_hour"])
#             print_debug_info(f"✅ 已移除日期错误行，剩余{len(df)}行")
#         else:
#             print_debug_info(f"✅ {file_name} 日期格式全部符合预期")
#         return df
#     except Exception as e:
#         raise RuntimeError(f"{file_name} 日期解析失败：{str(e)}")
#
#
# def check_missing_values(df, file_name):
#     """检查空值并打印统计（仅处理原始列，避免提前引用未生成的列）"""
#     missing_stats = df.isna().sum()
#     missing_cols = missing_stats[missing_stats > 0].to_dict()
#     if missing_cols:
#         print_debug_info(f"⚠️ {file_name} 存在空值：{missing_cols}", level="WARNING")
#         # 只填充原始数值列（hour/weekday/station_id_enc还未生成，不能包含）
#         raw_num_cols = [
#             "inflow", "outflow", "latitude", "longitude", "temperature_c",
#             "pressure_hpa", "precipitation_mm", "capacity"
#         ]
#         for col in raw_num_cols:
#             if col in missing_cols:
#                 df[col] = df[col].fillna(df[col].mean())
#                 print_debug_info(f"✅ {file_name} 列{col}空值已用均值填充")
#         # 删除station_id空值行
#         if "station_id" in missing_cols:
#             df = df.dropna(subset=["station_id"])
#             print_debug_info(f"✅ {file_name} station_id空值行已删除")
#     else:
#         print_debug_info(f"✅ {file_name} 无空值")
#     return df
#
#
# # ===================== 核心数据处理函数 =====================
# def load_and_merge_all_csv():
#     """加载并合并所有月份的CSV，带全链路调试"""
#     # 1. 查找所有CSV文件
#     csv_files = sorted(DATA_DIR.glob("*.csv"))
#     if not csv_files:
#         raise FileNotFoundError(f"在 {DATA_DIR} 未找到任何CSV文件")
#     print_debug_info(f"📁 共找到{len(csv_files)}个CSV文件：{[f.name for f in csv_files]}")
#
#     # 2. 逐个加载并检查
#     dfs = []
#     for csv_file in csv_files:
#         print_debug_info(f"\n===== 处理文件：{csv_file.name} =====")
#         # 检查文件存在
#         check_file_exists(csv_file)
#         # 加载CSV（适配逗号分隔）
#         df = pd.read_csv(csv_file, sep=",")
#         print_debug_info(f"✅ 加载完成，原始行数：{len(df)}")
#         # 检查列
#         check_columns(df, csv_file.name)
#         # 检查日期格式
#         df = check_date_format(df, csv_file.name)
#         # 检查空值
#         df = check_missing_values(df, csv_file.name)
#         # 追加到列表
#         dfs.append(df)
#
#     # 3. 合并所有数据
#     merged_df = pd.concat(dfs, ignore_index=True)
#     # 按时间+站点排序
#     merged_df = merged_df.sort_values(["date_hour", "station_id"])
#     print_debug_info(f"\n📊 合并后总数据量：{merged_df.shape[0]}行 × {merged_df.shape[1]}列")
#     print_debug_info(f"📅 时间范围：{merged_df['date_hour'].min()} ~ {merged_df['date_hour'].max()}")
#     print_debug_info(f"🚲 站点数量：{merged_df['station_id'].nunique()}个")
#     return merged_df
#
#
# def preprocess_bike_data(merged_df):
#     """数据预处理 + 序列构造，带调试打印"""
#     print_debug_info("\n===== 开始特征工程 =====")
#     # 1. 时间特征提取
#     merged_df["hour"] = merged_df["date_hour"].dt.hour
#     merged_df["weekday"] = merged_df["date_hour"].dt.weekday
#     merged_df["is_holiday"] = merged_df["weekday"].apply(lambda x: 1 if x >= 5 else 0)
#     print_debug_info(f"✅ 时间特征提取完成：新增hour/weekday/is_holiday列")
#
#     # 2. 站点ID编码
#     le = LabelEncoder()
#     merged_df["station_id_enc"] = le.fit_transform(merged_df["station_id"])
#     print_debug_info(f"✅ 站点ID编码完成：共编码{len(le.classes_)}个站点")
#
#     # 3. 数值特征归一化（使用全局配置的11个特征）
#     scaler = MinMaxScaler(feature_range=(0, 1))
#     merged_df[NUM_COLS_FULL] = scaler.fit_transform(merged_df[NUM_COLS_FULL])
#     print_debug_info(f"✅ 数值特征归一化完成：共{len(NUM_COLS_FULL)}个特征 → {NUM_COLS_FULL}")
#
#     # 4. 按站点构造LSTM序列（带调试）
#     print_debug_info("\n===== 开始构造LSTM序列 =====")
#     X, y = [], []
#     failed_stations = []  # 记录构造序列失败的站点
#     unique_stations = merged_df["station_id"].unique()
#
#     for idx, station in enumerate(unique_stations):
#         if (idx + 1) % 10 == 0:  # 每10个站点打印进度
#             print_debug_info(f"进度：{idx + 1}/{len(unique_stations)} 个站点")
#
#         s_df = merged_df[merged_df["station_id"] == station].sort_values("date_hour")
#         # 检查站点数据量是否足够构造序列
#         if len(s_df) <= SEQ_LEN:
#             failed_stations.append(station)
#             print_debug_info(f"⚠️ 站点{station}数据量不足（仅{len(s_df)}行），跳过构造序列", level="WARNING")
#             continue
#
#         # 提取特征（11个特征）和目标
#         features = s_df[NUM_COLS_FULL].values  # 直接使用全局配置的11个特征
#         targets = s_df[["inflow", "outflow"]].values  # 目标值保持原始归一化后的值
#
#         # 滑动窗口构造序列
#         for i in range(len(features) - SEQ_LEN):
#             X.append(features[i:i + SEQ_LEN])
#             y.append(targets[i + SEQ_LEN])
#
#     # 序列构造完成统计
#     X = np.array(X)
#     y = np.array(y)
#     print_debug_info(f"\n✅ 序列构造完成：")
#     print_debug_info(f"   - 有效站点数：{len(unique_stations) - len(failed_stations)} / {len(unique_stations)}")
#     print_debug_info(f"   - 失败站点：{failed_stations if failed_stations else '无'}")
#     print_debug_info(f"   - 输入序列形状：X = {X.shape}（样本数 × 时间步 × 特征数）")
#     print_debug_info(f"   - 输出目标形状：y = {y.shape}（样本数 × 2）")
#     print_debug_info(f"   - 输入特征数：{X.shape[2]}（预期11，实际{X.shape[2]}）")  # 新增打印，提前验证
#     return X, y, scaler, le
#
#
# # ===================== 主函数 =====================
# if __name__ == "__main__":
#     try:
#         # 1. 加载合并数据
#         merged_df = load_and_merge_all_csv()
#         # 2. 预处理+构造序列
#         X, y, scaler, le = preprocess_bike_data(merged_df)
#         # 3. 保存结果
#         save_paths = [
#             DATA_DIR / "X_all_seq.npy",
#             DATA_DIR / "y_all_seq.npy"
#         ]
#         np.save(save_paths[0], X)
#         np.save(save_paths[1], y)
#         print_debug_info(f"\n🎉 所有处理完成！")
#         print_debug_info(f"   - 序列数据保存路径：{save_paths[0]}")
#         print_debug_info(f"   - 目标数据保存路径：{save_paths[1]}")
#         print_debug_info(f"   - 最终X特征数：{X.shape[2]}（已对齐论文要求的11个特征）")
#     except Exception as e:
#         print_debug_info(f"\n❌ 处理失败：{str(e)}", level="ERROR")
#         raise  # 抛出异常，方便定位错误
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


# ===================== 主函数 =====================
if __name__ == "__main__":
    try:
        merged_df = load_and_merge_all_csv()
        X_train, y_train, X_test, y_test, scaler, le = preprocess_bike_data_fixed(merged_df)
        print_debug_info("\n🎉 数据处理完成！已修正归一化+拆分逻辑，保存scaler")
    except Exception as e:
        print_debug_info(f"\n❌ 处理失败：{str(e)}", level="ERROR")
        raise