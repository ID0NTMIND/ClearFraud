"""Быстрый аудит датасета ClearFraud (Kaggle: Credit Card Fraud Detection Dataset 2026).

Печатает компактную сводку: схема, пропуски, таргеты, дубликаты,
согласованность признаков и таргета, подозрения на утечки.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "credit_card_fraud_detection_2026.csv"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


df = pd.read_csv(DATA)
info: dict = {}

section("1. SHAPE / DTYPES")
print(f"shape = {df.shape}")
print(f"memory = {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
print(df.dtypes.to_string())

section("2. MISSING / DUPLICATES / CONSTANTS")
miss = df.isna().sum()
print("total missing:", int(miss.sum()))
print(miss[miss > 0].to_string() if (miss > 0).any() else "no missing values")
print("fully duplicated rows:", int(df.duplicated().sum()))
print("duplicated transaction_id:", int(df["transaction_id"].duplicated().sum()))
const = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
print("constant columns:", const)

section("3. UNIQUE COUNTS")
print(df.nunique().sort_values().to_string())

section("4. TARGETS")
print(df["is_fraud"].value_counts().to_string())
print(f"fraud rate = {df['is_fraud'].mean():.4f}")
print("\nfraud_type overall:")
print(df["fraud_type"].value_counts(dropna=False).to_string())
print("\ncrosstab is_fraud x fraud_type:")
print(pd.crosstab(df["fraud_type"], df["is_fraud"], margins=True).to_string())
print("\nfraud_amount_lost: zeros =", int((df["fraud_amount_lost"] == 0).sum()))
print("crosstab is_fraud x (amount_lost>0):")
print(pd.crosstab(df["is_fraud"], df["fraud_amount_lost"] > 0).to_string())
print("\namount_lost by is_fraud:")
print(df.groupby("is_fraud")["fraud_amount_lost"].describe().to_string())

section("5. TIME COVERAGE / ORDERING")
dt = pd.to_datetime(df["transaction_datetime"], errors="coerce")
print("parse failures:", int(dt.isna().sum()))
print("min:", dt.min(), " max:", dt.max())
print("monotonic increasing:", bool(dt.is_monotonic_increasing))
print("unique days:", dt.dt.date.nunique())
print("rows per month:")
print(dt.dt.to_period("M").value_counts().sort_index().to_string())

section("6. CUSTOMER / CARD / MERCHANT STRUCTURE")
for col in ["customer_id", "card_id", "merchant_id"]:
    vc = df[col].value_counts()
    print(f"{col}: n={df[col].nunique()}, per-id min/median/max = "
          f"{vc.min()}/{vc.median():.0f}/{vc.max()}")
cust = df.groupby("customer_id")["is_fraud"].agg(["sum", "count", "mean"])
print("customers with >=1 fraud:", int((cust["sum"] > 0).sum()),
      "of", len(cust))
print("customers with mixed labels:",
      int(((cust["sum"] > 0) & (cust["sum"] < cust["count"])).sum()))

section("7. CATEGORICALS")
for col in df.select_dtypes(include="object").columns:
    if col in ("transaction_id", "customer_id", "card_id", "merchant_id",
               "transaction_datetime"):
        continue
    vc = df[col].value_counts()
    print(f"\n-- {col} ({df[col].nunique()} uniques)")
    print(vc.head(12).to_string())

section("8. FRAUD RATE BY KEY FEATURES")
checks = {
    "high_risk_country": None,
    "card_present": None,
    "used_chip": None,
    "used_pin": None,
    "international_transaction": None,
    "is_weekend": None,
    "transaction_hour": None,
    "account_age_bucket": pd.cut(df["account_age_days"],
                                 [-1, 90, 365, 10**6],
                                 labels=["<90d", "90-365d", ">365d"]),
    "velocity_1h_bucket": pd.cut(df["transactions_last_1h"],
                                 [-1, 0, 2, 10**6],
                                 labels=["0", "1-2", "3+"]),
    "amount_vs_avg_bucket": pd.cut(df["amount_vs_avg_ratio"],
                                   [-1, 1, 3, 10, 10**6],
                                   labels=["<=1", "1-3", "3-10", ">10"]),
}
for name, s in checks.items():
    s = df[name] if s is None else s
    g = df.groupby(s, observed=True)["is_fraud"].agg(["mean", "count"])
    g["mean"] = (g["mean"] * 100).round(2)
    print(f"\n-- {name} (fraud rate %)")
    print(g.to_string())

section("9. LEAKAGE CHECKS")
# 9.1 perfect separation by a single feature?
for col in df.columns:
    if col in ("is_fraud", "fraud_type", "fraud_amount_lost"):
        continue
    if df[col].dtype == object or df[col].nunique() > 50:
        continue
    g = df.groupby(col)["is_fraud"].mean()
    if (g > 0.99).any() or (g < 0.01).all() and False:
        pass
# 9.2 velocity features vs actual history
d = df.copy()
d["dt"] = dt
d = d.sort_values(["customer_id", "dt"])
d["prev_dt"] = d.groupby("customer_id")["dt"].shift()
d["gap_h"] = (d["dt"] - d["prev_dt"]).dt.total_seconds() / 3600
d["calc_1h"] = d.groupby("customer_id")["dt"].transform(
    lambda s: s.diff().dt.total_seconds().div(3600).le(1).cumsum())
print("\ntransactions_last_1h vs count of prior tx within 1h (first 5 rows):")
print(d[["transactions_last_1h", "calc_1h", "gap_h"]].head().to_string())
print("corr(transactions_last_1h, calc_1h) =",
      round(d["transactions_last_1h"].corr(d["calc_1h"]), 4))
print("corr(transactions_last_1h, transactions_last_24h) =",
      round(df["transactions_last_1h"].corr(df["transactions_last_24h"]), 4))

# 9.3 amount_vs_avg_ratio consistency
calc_ratio = (df["transaction_amount"] /
              df["avg_transaction_amount_30d"].replace(0, np.nan))
print("corr(amount_vs_avg_ratio, amount/avg_30d) =",
      round(df["amount_vs_avg_ratio"].corr(calc_ratio), 4))
print("max abs diff:",
      round((df["amount_vs_avg_ratio"] - calc_ratio).abs().max(), 4))

section("10. DUPLICATE FEATURE VECTORS WITH DIFFERENT LABELS")
feat_cols = [c for c in df.columns
             if c not in ("transaction_id", "is_fraud", "fraud_type",
                          "fraud_amount_lost", "transaction_datetime")]
dup_mask = df.duplicated(subset=feat_cols, keep=False)
print("rows in duplicated feature vectors:", int(dup_mask.sum()))
if dup_mask.any():
    conflicts = df[dup_mask].groupby(feat_cols, dropna=False)["is_fraud"].nunique()
    print("conflicting groups:", int((conflicts > 1).sum()))

section("11. SAME-TRANSACTION SIGNALS (near-duplicate)")
# одинаковые customer+datetime = дубли транзакции
key = ["customer_id", "transaction_datetime"]
print("same customer+datetime rows:", int(df.duplicated(subset=key).sum()))

section("12. NUMERIC SUMMARY")
print(df.select_dtypes(include=np.number).describe().T.to_string())

section("13. FRAUD BY customer_id FOLD-LEAKAGE")
print("unique customers in fraud set:", df.loc[df.is_fraud == 1, "customer_id"].nunique())
print("top customers by fraud count:")
print(df[df.is_fraud == 1]["customer_id"].value_counts().head(10).to_string())

REPORTS.mkdir(exist_ok=True)
summary = {
    "shape": list(df.shape),
    "columns": list(df.columns),
    "fraud_rate": float(df["is_fraud"].mean()),
    "n_fraud": int(df["is_fraud"].sum()),
    "n_customers": int(df["customer_id"].nunique()),
    "n_merchants": int(df["merchant_id"].nunique()),
    "date_min": str(dt.min()),
    "date_max": str(dt.max()),
}
(REPORTS / "audit_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nsaved", REPORTS / "audit_summary.json")
