"""Сборка итогового датасета для моделирования.

Вход:  data/credit_card_fraud_detection_2026.csv (raw, Kaggle)
Выход: data/processed/clearfraud.parquet        — все поля + производные + split/fold
       data/processed/clearfraud_model.parquet  — только признаки для обучения
       data/processed/clearfraud_targets.parquet— таргеты (отдельно, чтобы не утекли)
       data/processed/columns.json              — роли колонок
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "credit_card_fraud_detection_2026.csv"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW)
df["dt"] = pd.to_datetime(df["transaction_datetime"])
df = df.sort_values("dt").reset_index(drop=True)

# --- производные признаки ---------------------------------------------------
df["dow_true"] = df["dt"].dt.day_of_week                       # 0=Monday
df["is_weekend_true"] = df["dow_true"].isin([5, 6]).astype(int)
df["hour_sin"] = np.sin(2 * np.pi * df["transaction_hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["transaction_hour"] / 24)
df["amount_log"] = np.log1p(df["transaction_amount"])
df["amount_last_1h_log"] = np.log1p(df["amount_last_1h"])
df["amount_last_24h_log"] = np.log1p(df["amount_last_24h"])
df["days_since_tx_log"] = np.log1p(df["days_since_last_transaction"])
df["browser_missing"] = df["browser"].isna().astype(int)
df["browser_filled"] = df["browser"].fillna("not_applicable")

# честный интервал от предыдущей транзакции клиента (только прошлое)
df = df.sort_values(["customer_id", "dt"]).reset_index(drop=True)
prev = df.groupby("customer_id")["dt"].shift()
df["gap_hours_true"] = (df["dt"] - prev).dt.total_seconds() / 3600
df["is_first_customer_tx"] = prev.isna().astype(int)

# --- разбиение --------------------------------------------------------------
def time_split(d):
    if d <= pd.Timestamp("2026-08-31 23:59:59"):
        return "train"
    if d <= pd.Timestamp("2026-10-31 23:59:59"):
        return "valid"
    return "test"


df["split"] = df["dt"].map(time_split)

gkf = GroupKFold(n_splits=5)
df["fold"] = -1
for k, (_, va) in enumerate(gkf.split(df, df["is_fraud"],
                                       groups=df["customer_id"])):
    df.loc[df.index[va], "fold"] = k

# --- роли колонок -----------------------------------------------------------
TARGETS = ["is_fraud", "fraud_type", "fraud_amount_lost"]
IDS = ["transaction_id", "customer_id", "card_id", "merchant_id"]
LEAKAGE = {
    "fraud_type": "полностью определяется is_fraud (Legitimate=0); утечка",
    "fraud_amount_lost": ">0 ровно у фрода и = 0.6-1.0 * amount; утечка",
}
REDUNDANT = {
    "international_transaction": "== (merchant_country != 'USA'), 100% совпадение",
    "high_risk_country": "== merchant_country in {China,Nigeria,Russia,Romania}",
    "card_present": "== (transaction_channel == 'In-store'), 100% совпадение",
    "transaction_day_of_week": "не совпадает с datetime у 100% строк",
    "is_weekend": "следствие битого transaction_day_of_week",
}
DERIVED = ["dow_true", "is_weekend_true", "hour_sin", "hour_cos", "amount_log",
           "amount_last_1h_log", "amount_last_24h_log", "days_since_tx_log",
           "browser_missing", "browser_filled", "gap_hours_true",
           "is_first_customer_tx"]
SERVICE = ["dt", "split", "fold"]

cols = {
    "ids": IDS,
    "targets": TARGETS,
    "leakage": LEAKAGE,
    "redundant": REDUNDANT,
    "derived": DERIVED,
    "service": SERVICE,
    "numerical": [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
                  and c not in TARGETS + IDS + SERVICE + DERIVED],
    "categorical": [c for c in df.columns
                    if not pd.api.types.is_numeric_dtype(df[c])],
}
(OUT / "columns.json").write_text(
    json.dumps(cols, indent=2, ensure_ascii=False), encoding="utf-8")

drop_for_model = set(IDS + TARGETS + SERVICE + list(REDUNDANT)
                     + ["transaction_datetime"])
feat_cols = [c for c in df.columns if c not in drop_for_model]
model = df[feat_cols + ["is_fraud"]].copy()
model["split"] = df["split"]
model["fold"] = df["fold"]

df.to_parquet(OUT / "clearfraud.parquet", index=False)
model.to_parquet(OUT / "clearfraud_model.parquet", index=False)
df[["transaction_id"] + TARGETS].to_parquet(
    OUT / "clearfraud_targets.parquet", index=False)

print("full  :", df.shape, "->", OUT / "clearfraud.parquet")
print("model :", model.shape, "->", OUT / "clearfraud_model.parquet")
print("target:", df[["transaction_id"] + TARGETS].shape)
print("\nsplit sizes:")
print(df["split"].value_counts().to_string())
print("\nfraud rate by split:")
print(df.groupby("split")["is_fraud"].agg(["mean", "size"]).round(4).to_string())
print("\nfold sizes:")
print(df["fold"].value_counts().sort_index().to_string())
print("\nfeature list for modeling (%d):" % len(feat_cols))
print(feat_cols)
