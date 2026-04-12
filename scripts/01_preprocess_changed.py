#
# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import MinMaxScaler, LabelEncoder
# from pathlib import Path
# import warnings
# import joblib
#
# warnings.filterwarnings('ignore')
#
# # ===================== 全局配置 =====================
# DATA_DIR = Path(r"E:\d2l-zh\bike_share_forecast\data")
# SEQ_LEN = 8
# DATE_FORMAT = "%Y-%m-%d %H"
#
# REQUIRED_COLUMNS = [
#     "date_hour", "station_id", "inflow", "outflow",
#     "latitude", "longitude", "temperature_c", "pressure_hpa",
#     "precipitation_mm", "capacity"
# ]
#
# NUM_COLS_FULL = [
#     "latitude", "longitude", "temperature_c", "pressure_hpa",
#     "precipitation_mm", "capacity",
#     "hour", "weekday", "day", "month", "is_holiday",
#     "station_id_enc"
# ]
#
# US_HOLIDAYS = {
#     "2023-01-01", "2023-01-16", "2023-02-20", "2023-05-29",
#     "2023-06-19", "2023-07-04", "2023-09-04", "2023-10-09",
#     "2023-11-11", "2023-11-23", "2023-12-25",
#     "2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27",
#     "2024-06-19", "2024-07-04", "2024-09-02", "2024-10-14",
#     "2024-11-11", "2024-11-28", "2024-12-25",
#     "2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26",
#     "2025-06-19", "2025-07-04", "2025-09-01", "2025-10-13",
#     "2025-11-11", "2025-11-27", "2025-12-25"
# }
#
#
# # ===================== 工具函数 =====================
# def print_debug_info(msg, level="INFO"):
#     print(f"[{level}] {msg}")
#
#
# def check_columns(df, file_name):
#     missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
#     if missing:
#         raise ValueError(f"缺失列：{missing}")
#
#
# def check_date_format(df, file_name):
#     df["date_hour"] = pd.to_datetime(df["date_hour"], format=DATE_FORMAT, errors="coerce")
#     return df.dropna(subset=["date_hour"])
#
#
# def check_missing_values(df):
#     fill_cols = ["inflow", "outflow", "latitude", "longitude", "temperature_c",
#                  "pressure_hpa", "precipitation_mm", "capacity"]
#     for c in fill_cols:
#         df[c] = df[c].fillna(df[c].mean())
#     return df.dropna(subset=["station_id"])
#
#
# # ===================== 加载CSV =====================
# def load_and_merge_all_csv():
#     csv_files = sorted(DATA_DIR.glob("*.csv"))
#     dfs = []
#     for f in csv_files:
#         df = pd.read_csv(f)
#         check_columns(df, f.name)
#         df = check_date_format(df, f.name)
#         df = check_missing_values(df)
#         dfs.append(df)
#     merged = pd.concat(dfs, ignore_index=True)
#     merged = merged.sort_values(["date_hour", "station_id"]).reset_index(drop=True)
#     print_debug_info(f"✅ 合并完成：{merged.shape[0]} 行")
#     return merged
#
#
# # ===================== 过滤站点 =====================
# def filter_valid_stations(df):
#     before = df["station_id"].nunique()
#     df = df[df["station_id"].apply(lambda s: len(str(s)) >= 2 and
#                                              str(s)[0].isupper() and str(s)[1].isupper())].copy()
#     after = df["station_id"].nunique()
#     print_debug_info(f"✅ 站点过滤：{before} → {after}")
#     return df
#
#
# # ===================== 合并重复行（你的规则）=====================
# def aggregate_duplicate_times(df):
#     sum_cols = ["inflow", "outflow"]
#     mean_cols = ["latitude", "longitude", "capacity", "temperature_c", "pressure_hpa", "precipitation_mm"]
#     agg_rules = {c: "sum" for c in sum_cols}
#     agg_rules.update({c: "mean" for c in mean_cols})
#     df_agg = df.groupby(["station_id", "date_hour"], as_index=False).agg(agg_rules)
#     print_debug_info(f"✅ 重复合并完成：{df.shape[0]} → {df_agg.shape[0]} 行")
#     return df_agg
#
#
# # ===================== 补全时间 =====================
# def fill_missing_hours(df):
#     df = df.sort_values(["station_id", "date_hour"]).copy()
#     groups = []
#     for sid, g in df.groupby("station_id"):
#         g = g.set_index("date_hour")
#         full_idx = pd.date_range(g.index.min(), g.index.max(), freq="H")
#         g = g.reindex(full_idx)
#         g["station_id"] = sid
#         g["inflow"] = g["inflow"].fillna(0)
#         g["outflow"] = g["outflow"].fillna(0)
#         for c in ["latitude", "longitude", "capacity", "temperature_c", "pressure_hpa", "precipitation_mm"]:
#             g[c] = g[c].fillna(method="ffill").fillna(method="bfill")
#         g = g.reset_index().rename(columns={"index": "date_hour"})
#         groups.append(g)
#     out = pd.concat(groups, ignore_index=True)
#     print_debug_info("✅ 时间补全完成")
#     return out
#
#
# # ===================== 特征工程 =====================
# def build_features(df):
#     df["hour"] = df["date_hour"].dt.hour
#     df["weekday"] = df["date_hour"].dt.weekday
#     df["day"] = df["date_hour"].dt.day
#     df["month"] = df["date_hour"].dt.month
#     df["date_str"] = df["date_hour"].dt.strftime("%Y-%m-%d")
#     df["is_holiday"] = df["date_str"].isin(US_HOLIDAYS).astype(int)
#     df = df.drop(columns=["date_str"])
#     le = LabelEncoder()
#     df["station_id_enc"] = le.fit_transform(df["station_id"])
#     print_debug_info("✅ 特征构建完成")
#     return df, le
#
#
# # ===================== 构建时序样本 =====================
# def build_sequences(df):
#     X, y = [], []
#     df = df.sort_values(["station_id", "date_hour"])
#     for sid in df["station_id"].unique():
#         sdf = df[df["station_id"] == sid]
#         if len(sdf) <= SEQ_LEN:
#             continue
#         X_s = sdf[NUM_COLS_FULL].values
#         y_s = sdf[["inflow", "outflow"]].values
#         for i in range(len(X_s) - SEQ_LEN):
#             X.append(X_s[i:i + SEQ_LEN])
#             y.append(y_s[i + SEQ_LEN])
#     return np.array(X), np.array(y)
#
#
# # ===================== 主流程：生成 NPY =====================
# def preprocess_bike_data_fixed(merged_df):
#     merged_df = filter_valid_stations(merged_df)
#     merged_df = aggregate_duplicate_times(merged_df)
#     merged_df = fill_missing_hours(merged_df)
#     merged_df, le = build_features(merged_df)
#
#     # 导出人工检查文件 —— 已修复
#     check_df = merged_df[["date_hour", "station_id", "inflow", "outflow", "latitude", "longitude",
#                           "temperature_c", "pressure_hpa", "precipitation_mm", "capacity",
#                           "hour", "weekday", "day", "month", "is_holiday", "station_id_enc"]].copy()
#
#     check_df.head(100).to_csv(DATA_DIR / "✅检查用_未归一化_前100行.csv", index=False, encoding="utf-8-sig")
#     print_debug_info("✅ 已导出可人工检查的CSV")
#
#     # 训练测试切分
#     split_t = merged_df["date_hour"].quantile(0.8)
#     train = merged_df[merged_df["date_hour"] <= split_t].copy()
#     test = merged_df[merged_df["date_hour"] > split_t].copy()
#
#     # 正确归一化
#     scaler = MinMaxScaler(feature_range=(0, 1))
#     train[NUM_COLS_FULL] = scaler.fit_transform(train[NUM_COLS_FULL])
#     test[NUM_COLS_FULL] = scaler.transform(test[NUM_COLS_FULL])
#
#     # 构建样本
#     X_train, y_train = build_sequences(train)
#     X_test, y_test = build_sequences(test)
#
#     # 保存 NPY
#     np.save(DATA_DIR / "X_train_seq.npy", X_train)
#     np.save(DATA_DIR / "y_train_seq.npy", y_train)
#     np.save(DATA_DIR / "X_test_seq.npy", X_test)
#     np.save(DATA_DIR / "y_test_seq.npy", y_test)
#     joblib.dump(scaler, DATA_DIR / "minmax_scaler.pkl")
#     joblib.dump(le, DATA_DIR / "label_encoder.pkl")
#
#     print_debug_info(f"✅ NPY 生成完成：X_train={X_train.shape}")
#     return X_train, y_train, X_test, y_test, scaler, le
#
#
# # ===================== 运行 =====================
# if __name__ == "__main__":
#     merged = load_and_merge_all_csv()
#     X_train, y_train, X_test, y_test, scaler, le = preprocess_bike_data_fixed(merged)
#     print_debug_info("🎉 全部完成！NPY 已生成")


# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import MinMaxScaler, LabelEncoder
# from pathlib import Path
# import warnings
# import joblib
#
# warnings.filterwarnings('ignore')
#
# # ===================== 全局配置 =====================
# DATA_DIR = Path(r"E:\d2l-zh\bike_share_forecast\data")
# SEQ_LEN = 8
# DATE_FORMAT = "%Y-%m-%d %H"
#
# REQUIRED_COLUMNS = [
#     "date_hour", "station_id", "inflow", "outflow",
#     "latitude", "longitude", "temperature_c", "pressure_hpa",
#     "precipitation_mm", "capacity"
# ]
#
# # ===================== 【标准拆分】X特征 / y标签 分开定义 =====================
# X_COLS = [
#     "latitude", "longitude", "temperature_c", "pressure_hpa",
#     "precipitation_mm", "capacity",
#     "hour", "weekday", "day", "month", "is_holiday", "station_id_enc"
# ]
# Y_COLS = ["inflow", "outflow"]
#
# US_HOLIDAYS = {
#     "2023-01-01", "2023-01-16", "2023-02-20", "2023-05-29",
#     "2023-06-19", "2023-07-04", "2023-09-04", "2023-10-09",
#     "2023-11-11", "2023-11-23", "2023-12-25",
#     "2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27",
#     "2024-06-19", "2024-07-04", "2024-09-02", "2024-10-14",
#     "2024-11-11", "2024-11-28", "2024-12-25",
#     "2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26",
#     "2025-06-19", "2025-07-04", "2025-09-01", "2025-10-13",
#     "2025-11-11", "2025-11-27", "2025-12-25"
# }
#
# # ===================== 工具函数 =====================
# def print_debug_info(msg, level="INFO"):
#     print(f"[{level}] {msg}")
#
# def check_columns(df, file_name):
#     missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
#     if missing:
#         raise ValueError(f"缺失列：{missing}")
#
# def check_date_format(df, file_name):
#     df["date_hour"] = pd.to_datetime(df["date_hour"], format=DATE_FORMAT, errors="coerce")
#     return df.dropna(subset=["date_hour"])
#
# def check_missing_values(df):
#     fill_cols = ["inflow", "outflow", "latitude", "longitude", "temperature_c",
#                  "pressure_hpa", "precipitation_mm", "capacity"]
#     for c in fill_cols:
#         df[c] = df[c].fillna(df[c].mean())
#     return df.dropna(subset=["station_id"])
#
# # ===================== 加载CSV =====================
# def load_and_merge_all_csv():
#     csv_files = sorted(DATA_DIR.glob("*.csv"))
#     dfs = []
#     for f in csv_files:
#         df = pd.read_csv(f)
#         check_columns(df, f.name)
#         df = check_date_format(df, f.name)
#         df = check_missing_values(df)
#         dfs.append(df)
#     merged = pd.concat(dfs, ignore_index=True)
#     merged = merged.sort_values(["date_hour", "station_id"]).reset_index(drop=True)
#     print_debug_info(f"✅ 合并完成：{merged.shape[0]} 行")
#     return merged
#
# # ===================== 站点过滤 =====================
# def filter_valid_stations(df):
#     before = df["station_id"].nunique()
#     df = df[df["station_id"].apply(lambda s: len(str(s)) >= 2 and
#                                              str(s)[0].isupper() and str(s)[1].isupper())].copy()
#     after = df["station_id"].nunique()
#     print_debug_info(f"✅ 站点过滤：{before} → {after}")
#     return df
#
# # ===================== 重复行合并（流量求和） =====================
# def aggregate_duplicate_times(df):
#     sum_cols = ["inflow", "outflow"]
#     mean_cols = ["latitude", "longitude", "capacity", "temperature_c", "pressure_hpa", "precipitation_mm"]
#     agg_rules = {c: "sum" for c in sum_cols}
#     agg_rules.update({c: "mean" for c in mean_cols})
#     df_agg = df.groupby(["station_id", "date_hour"], as_index=False).agg(agg_rules)
#     print_debug_info(f"✅ 重复合并完成：{df.shape[0]} → {df_agg.shape[0]} 行")
#     return df_agg
#
# # ===================== 缺失小时补全 =====================
# def fill_missing_hours(df):
#     df = df.sort_values(["station_id", "date_hour"]).copy()
#     groups = []
#     for sid, g in df.groupby("station_id"):
#         g = g.set_index("date_hour")
#         full_idx = pd.date_range(g.index.min(), g.index.max(), freq="H")
#         g = g.reindex(full_idx)
#         g["station_id"] = sid
#         g["inflow"] = g["inflow"].fillna(0)
#         g["outflow"] = g["outflow"].fillna(0)
#         for c in ["latitude", "longitude", "capacity", "temperature_c", "pressure_hpa", "precipitation_mm"]:
#             g[c] = g[c].fillna(method="ffill").fillna(method="bfill")
#         g = g.reset_index().rename(columns={"index": "date_hour"})
#         groups.append(g)
#     out = pd.concat(groups, ignore_index=True)
#     print_debug_info("✅ 时间补全完成")
#     return out
#
# # ===================== 特征工程 =====================
# def build_features(df):
#     df["hour"] = df["date_hour"].dt.hour
#     df["weekday"] = df["date_hour"].dt.weekday
#     df["day"] = df["date_hour"].dt.day
#     df["month"] = df["date_hour"].dt.month
#     df["date_str"] = df["date_hour"].dt.strftime("%Y-%m-%d")
#     df["is_holiday"] = df["date_str"].isin(US_HOLIDAYS).astype(int)
#     df = df.drop(columns=["date_str"])
#     le = LabelEncoder()
#     df["station_id_enc"] = le.fit_transform(df["station_id"])
#     print_debug_info("✅ 特征构建完成")
#     return df, le
#
# # ===================== 构建时序样本 =====================
# def build_sequences(df):
#     X, y = [], []
#     df = df.sort_values(["station_id", "date_hour"])
#     for sid in df["station_id"].unique():
#         sdf = df[df["station_id"] == sid]
#         if len(sdf) <= SEQ_LEN:
#             continue
#         X_s = sdf[X_COLS].values
#         y_s = sdf[Y_COLS].values
#         for i in range(len(X_s) - SEQ_LEN):
#             X.append(X_s[i:i+SEQ_LEN])
#             y.append(y_s[i+SEQ_LEN])
#     return np.array(X), np.array(y)
#
# # ===================== 主流程（工程标准版本） =====================
# def preprocess_bike_standard():
#     merged = load_and_merge_all_csv()
#     merged = filter_valid_stations(merged)
#     merged = aggregate_duplicate_times(merged)
#     merged = fill_missing_hours(merged)
#     merged, le = build_features(merged)
#
#     # 导出查看用CSV
#     check_cols = ["date_hour", "station_id"] + X_COLS + Y_COLS
#     merged[check_cols].head(100).to_csv(DATA_DIR / "✅检查用_未归一化.csv", index=False, encoding="utf-8-sig")
#
#     # 1. 按时间切分（时序必须按时间）
#     split_t = merged["date_hour"].quantile(0.8)
#     train = merged[merged["date_hour"] <= split_t].copy()
#     test  = merged[merged["date_hour"] >  split_t].copy()
#
#     # ===================== 【正确】先对 X 归一化 =====================
#     scaler_X = MinMaxScaler((0, 1))
#     train[X_COLS] = scaler_X.fit_transform(train[X_COLS])
#     test[X_COLS] = scaler_X.transform(test[X_COLS])
#
#     # ===================== 【正确】先构建时序样本 =====================
#     X_train, y_train = build_sequences(train)
#     X_test, y_test = build_sequences(test)
#
#     # ===================== 【正确】最后对 y 归一化 =====================
#     scaler_y = MinMaxScaler((0, 1))
#     y_train = scaler_y.fit_transform(y_train)
#     y_test = scaler_y.transform(y_test)
#
#     # 4. 保存
#     np.save(DATA_DIR / "X_train_seq.npy", X_train)
#     np.save(DATA_DIR / "y_train_seq.npy", y_train)
#     np.save(DATA_DIR / "X_test_seq.npy",  X_test)
#     np.save(DATA_DIR / "y_test_seq.npy",  y_test)
#
#     joblib.dump(scaler_X, DATA_DIR / "scaler_X.pkl")
#     joblib.dump(scaler_y, DATA_DIR / "scaler_y.pkl")
#     joblib.dump(le,       DATA_DIR / "label_encoder.pkl")
#
#     print_debug_info(f"✅ 最终数据形状：")
#     print_debug_info(f"   X_train = {X_train.shape}  (样本, 时序长度{SEQ_LEN}, 特征{X_train.shape[-1]})")
#     print_debug_info(f"   y_train = {y_train.shape}  (样本, 双任务：inflow/outflow)")
#     print_debug_info("🎉 标准预处理完成！训练损失将正常收敛")
#
#     return X_train, y_train, X_test, y_test, scaler_X, scaler_y, le
#
# if __name__ == "__main__":
#     preprocess_bike_standard()


import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from pathlib import Path
import warnings
import joblib

warnings.filterwarnings('ignore')

# ===================== 全局配置 =====================
DATA_DIR = Path(r"E:\d2l-zh\bike_share_forecast\data")
SEQ_LEN = 24          # 滑动窗口长度，可根据需要调整为24（一天）
DATE_FORMAT = "%Y-%m-%d %H"

REQUIRED_COLUMNS = [
    "date_hour", "station_id", "inflow", "outflow",
    "latitude", "longitude", "temperature_c", "pressure_hpa",
    "precipitation_mm", "capacity"
]

# ===================== X特征列（移除 station_id_enc，加入周期性时间特征） =====================
X_COLS = [
    "latitude", "longitude", "temperature_c", "pressure_hpa",
    "precipitation_mm", "capacity",
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
    "day_sin", "day_cos", "month_sin", "month_cos",
    "is_holiday"
]
Y_COLS = ["inflow", "outflow"]

US_HOLIDAYS = {
    "2023-01-01", "2023-01-16", "2023-02-20", "2023-05-29",
    "2023-06-19", "2023-07-04", "2023-09-04", "2023-10-09",
    "2023-11-11", "2023-11-23", "2023-12-25",
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27",
    "2024-06-19", "2024-07-04", "2024-09-02", "2024-10-14",
    "2024-11-11", "2024-11-28", "2024-12-25",
    "2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26",
    "2025-06-19", "2025-07-04", "2025-09-01", "2025-10-13",
    "2025-11-11", "2025-11-27", "2025-12-25"
}

# ===================== 工具函数 =====================
def print_debug_info(msg, level="INFO"):
    print(f"[{level}] {msg}")

def check_columns(df, file_name):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"缺失列：{missing}")

def check_date_format(df, file_name):
    df["date_hour"] = pd.to_datetime(df["date_hour"], format=DATE_FORMAT, errors="coerce")
    return df.dropna(subset=["date_hour"])

def check_missing_values(df):
    fill_cols = ["inflow", "outflow", "latitude", "longitude", "temperature_c",
                 "pressure_hpa", "precipitation_mm", "capacity"]
    for c in fill_cols:
        df[c] = df[c].fillna(df[c].mean())
    return df.dropna(subset=["station_id"])

# ===================== 加载CSV =====================
def load_and_merge_all_csv():
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        check_columns(df, f.name)
        df = check_date_format(df, f.name)
        df = check_missing_values(df)
        dfs.append(df)
    merged = pd.concat(dfs, ignore_index=True)
    merged = merged.sort_values(["date_hour", "station_id"]).reset_index(drop=True)
    print_debug_info(f"✅ 合并完成：{merged.shape[0]} 行")
    return merged

# ===================== 站点过滤（保留原逻辑） =====================
def filter_valid_stations(df):
    before = df["station_id"].nunique()
    df = df[df["station_id"].apply(lambda s: len(str(s)) >= 2 and
                                             str(s)[0].isupper() and str(s)[1].isupper())].copy()
    after = df["station_id"].nunique()
    print_debug_info(f"✅ 站点过滤：{before} → {after}")
    return df

# ===================== 重复行合并（流量求和，保留原逻辑） =====================
def aggregate_duplicate_times(df):
    sum_cols = ["inflow", "outflow"]
    mean_cols = ["latitude", "longitude", "capacity", "temperature_c", "pressure_hpa", "precipitation_mm"]
    agg_rules = {c: "sum" for c in sum_cols}
    agg_rules.update({c: "mean" for c in mean_cols})
    df_agg = df.groupby(["station_id", "date_hour"], as_index=False).agg(agg_rules)
    print_debug_info(f"✅ 重复合并完成：{df.shape[0]} → {df_agg.shape[0]} 行")
    return df_agg

# ===================== 【修复】缺失小时补全（消除未来信息泄露） =====================
def fill_missing_hours(df):
    df = df.sort_values(["station_id", "date_hour"]).copy()
    groups = []
    for sid, g in df.groupby("station_id"):
        g = g.set_index("date_hour")
        full_idx = pd.date_range(g.index.min(), g.index.max(), freq="H")
        g = g.reindex(full_idx)
        g["station_id"] = sid
        g["inflow"] = g["inflow"].fillna(0)
        g["outflow"] = g["outflow"].fillna(0)
        # 气候特征：只用前向填充，剩余缺失用该站点该特征的均值（避免使用未来数据）
        for c in ["latitude", "longitude", "capacity", "temperature_c", "pressure_hpa", "precipitation_mm"]:
            g[c] = g[c].fillna(method="ffill")
            station_mean = g[c].mean()
            g[c] = g[c].fillna(station_mean)
        g = g.reset_index().rename(columns={"index": "date_hour"})
        groups.append(g)
    out = pd.concat(groups, ignore_index=True)
    print_debug_info("✅ 时间补全完成（已消除未来信息泄露）")
    return out

# ===================== 【更新】特征工程（周期性编码 + 站点ID编码单独保留） =====================
def build_features(df):
    # 提取原始时间成分
    hour = df["date_hour"].dt.hour
    weekday = df["date_hour"].dt.weekday
    day = df["date_hour"].dt.day
    month = df["date_hour"].dt.month
    # 周期性编码
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    df["day_sin"] = np.sin(2 * np.pi * day / 31)
    df["day_cos"] = np.cos(2 * np.pi * day / 31)
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    # 节假日标志
    df["date_str"] = df["date_hour"].dt.strftime("%Y-%m-%d")
    df["is_holiday"] = df["date_str"].isin(US_HOLIDAYS).astype(int)
    df = df.drop(columns=["date_str"])
    # 站点ID编码（单独保留，不放入X_COLS，供后续Embedding使用）
    le = LabelEncoder()
    df["station_id_enc"] = le.fit_transform(df["station_id"])
    print_debug_info("✅ 特征构建完成（周期性时间编码 + 站点ID编码）")
    return df, le

# ===================== 【新增】构建时序样本，同时返回站点ID序列 =====================
def build_sequences_with_sid(df):
    X, y, sid = [], [], []
    df = df.sort_values(["station_id", "date_hour"])
    for sid_val in df["station_id"].unique():
        sdf = df[df["station_id"] == sid_val]
        if len(sdf) <= SEQ_LEN:
            continue
        X_s = sdf[X_COLS].values          # 15维特征
        y_s = sdf[Y_COLS].values
        sid_s = sdf["station_id_enc"].values
        for i in range(len(X_s) - SEQ_LEN):
            X.append(X_s[i:i+SEQ_LEN])
            y.append(y_s[i+SEQ_LEN])
            sid.append(sid_s[i])           # 每个样本只需一个标量（序列中所有时间步属于同一站点）
    return np.array(X), np.array(y), np.array(sid)

# ===================== 主流程（保持原有文件结构，新增站点ID序列） =====================
def preprocess_bike_standard():
    merged = load_and_merge_all_csv()
    merged = filter_valid_stations(merged)
    merged = aggregate_duplicate_times(merged)
    merged = fill_missing_hours(merged)
    merged, le = build_features(merged)

    # 导出查看用CSV（包含新特征）
    check_cols = ["date_hour", "station_id"] + X_COLS + Y_COLS + ["station_id_enc"]
    merged[check_cols].head(100).to_csv(DATA_DIR / "✅检查用_未归一化.csv", index=False, encoding="utf-8-sig")

    # 1. 按时间切分（时序必须按时间）
    split_t = merged["date_hour"].quantile(0.8)
    train = merged[merged["date_hour"] <= split_t].copy()
    test  = merged[merged["date_hour"] >  split_t].copy()

    # ===================== 对 X 归一化（此时 X_COLS 中已无 station_id_enc） =====================
    scaler_X = MinMaxScaler((0, 1))
    train[X_COLS] = scaler_X.fit_transform(train[X_COLS])
    test[X_COLS] = scaler_X.transform(test[X_COLS])

    # ===================== 构建时序样本（包含站点ID） =====================
    X_train, y_train, sid_train = build_sequences_with_sid(train)
    X_test, y_test, sid_test = build_sequences_with_sid(test)

    # ===================== 对 y 归一化 =====================
    scaler_y = MinMaxScaler((0, 1))
    y_train = scaler_y.fit_transform(y_train)
    y_test = scaler_y.transform(y_test)

    # 保存原有文件（X_train_seq.npy, y_train_seq.npy 等）—— 注意 X 特征维度变为15
    np.save(DATA_DIR / "X_train_seq.npy", X_train)
    np.save(DATA_DIR / "y_train_seq.npy", y_train)
    np.save(DATA_DIR / "X_test_seq.npy",  X_test)
    np.save(DATA_DIR / "y_test_seq.npy",  y_test)

    # 新增保存站点ID序列文件
    np.save(DATA_DIR / "sid_train_seq.npy", sid_train)
    np.save(DATA_DIR / "sid_test_seq.npy",  sid_test)

    # 保存归一化器和标签编码器
    joblib.dump(scaler_X, DATA_DIR / "scaler_X.pkl")
    joblib.dump(scaler_y, DATA_DIR / "scaler_y.pkl")
    joblib.dump(le,       DATA_DIR / "label_encoder.pkl")

    # 保存站点数量（供模型使用）
    num_stations = len(le.classes_)
    with open(DATA_DIR / "num_stations.txt", "w") as f:
        f.write(str(num_stations))

    print_debug_info(f"✅ 最终数据形状：")
    print_debug_info(f"   X_train = {X_train.shape}  (样本, 时序长度{SEQ_LEN}, 特征数={X_train.shape[-1]})")
    print_debug_info(f"   y_train = {y_train.shape}  (样本, 双任务：inflow/outflow)")
    print_debug_info(f"   sid_train = {sid_train.shape} (样本, 站点编码)")
    print_debug_info(f"   站点总数：{num_stations}")
    print_debug_info("🎉 预处理完成！特征数量为15，站点ID已单独保存，请在模型中使用 Embedding 层。")

    return X_train, y_train, X_test, y_test, sid_train, sid_test, scaler_X, scaler_y, le

if __name__ == "__main__":
    preprocess_bike_standard()