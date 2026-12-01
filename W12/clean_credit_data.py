import pandas as pd
import numpy as np

RANDOM_SEED = 42  # 固定 seed，任何隨機步驟都要用它，確保可重現
np.random.seed(RANDOM_SEED)

df = pd.read_csv("credit-dirty.csv", dtype=str, keep_default_na=False)
raw_rows = len(df)
print(f"處理前總列數: {raw_rows}")

# 1. ID：去除前後空白，排除空白與重複列（不可自行補編 ID）
df["ID"] = df["ID"].str.strip()
missing_id_mask = df["ID"] == ""
missing_id_count = int(missing_id_mask.sum())
df = df[~missing_id_mask].copy()
print(f"排除 ID 空白列數: {missing_id_count}（原因：識別欄位遺失且不可自行編號）")

dup_id_mask = df["ID"].duplicated(keep="first")
dup_id_count = int(dup_id_mask.sum())
df = df[~dup_id_mask].copy()
print(f"排除 ID 重複列數: {dup_id_count}（原因：同一批資料重複匯出，保留首筆並排除重複列）")

# 2. AGE：轉數值，將 'unknown'、空白及超出 [18, 100]（如 -1）設為空值 NA（Int64）
age_num = pd.to_numeric(df["AGE"].str.strip(), errors="coerce")
age_invalid_mask = age_num.isna() | (age_num < 18) | (age_num > 100)
df["AGE"] = age_num.where(~age_invalid_mask, np.nan).round(0).astype("Int64")

# 3. MARITAL_STATUS：將 '??'、'NULL' 與空白轉為標準空值 NA（保留欄位，後續建模須排除）
df["MARITAL_STATUS"] = df["MARITAL_STATUS"].str.strip()
valid_marital = {"single", "married", "divorced"}
df["MARITAL_STATUS"] = df["MARITAL_STATUS"].where(df["MARITAL_STATUS"].isin(valid_marital), np.nan)

# 4. PAY_0：將 'late' 及超出 [-2, 9] 的值轉為空值 NA（Int64），保留合法整數 -2..9
pay_num = pd.to_numeric(df["PAY_0"].str.strip(), errors="coerce")
pay_invalid_mask = pay_num.isna() | (pay_num < -2) | (pay_num > 9)
df["PAY_0"] = pay_num.where(~pay_invalid_mask, np.nan).round(0).astype("Int64")

# 5. BILL_AMT1：將空白與 'n/a' 轉為標準空值 NaN（數值型 float64）
df["BILL_AMT1"] = pd.to_numeric(df["BILL_AMT1"].str.strip(), errors="coerce")

# 6. default 與 LEAK_FUTURE_DEFAULT：轉為整數 Int64（範圍 0/1）
df["default"] = pd.to_numeric(df["default"].str.strip(), errors="coerce").astype("Int64")
df["LEAK_FUTURE_DEFAULT"] = pd.to_numeric(df["LEAK_FUTURE_DEFAULT"].str.strip(), errors="coerce").astype("Int64")

# 7. signup_at：統一轉換為 ISO-8601 UTC 格式（YYYY-MM-DDTHH:MM:SSZ），'not-a-date' 設為空值
parsed_dt = pd.to_datetime(df["signup_at"].str.strip(), errors="coerce", utc=True, format="mixed")
df["signup_at"] = parsed_dt.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
df["signup_at"] = df["signup_at"].where(parsed_dt.notna(), np.nan)

# 計算處理後總列數與 missing_rate（ID, PAY_0, default 任一欄為空值的列數 / 輸出總列數）
clean_rows = len(df)
excluded_rows = raw_rows - clean_rows
req_missing_mask = df["ID"].isna() | df["PAY_0"].isna() | df["default"].isna()
req_missing_count = int(req_missing_mask.sum())
missing_rate = req_missing_count / clean_rows if clean_rows > 0 else 0.0

print(f"處理後總列數: {clean_rows}")
print(f"被排除／隔離的列數: {excluded_rows}（ID 空白 {missing_id_count} 筆 + ID 重複 {dup_id_count} 筆）")
print(f"必要欄位 (ID, PAY_0, default) 任一為空值列數: {req_missing_count}")
print(f"missing_rate: {missing_rate:.4f} ({missing_rate * 100:.2f}%)")
print("\n各欄位清洗後空值數與比例:")
for col in df.columns:
    na_cnt = int(df[col].isna().sum())
    print(f"  {col}: {na_cnt} / {clean_rows} ({na_cnt / clean_rows * 100:.2f}%)")

# 輸出檔案必須包含 ID, PAY_0, default（系統會檢查），其他欄位也保留
df.to_csv("credit-clean.csv", index=False)
print("\n已輸出 credit-clean.csv")
