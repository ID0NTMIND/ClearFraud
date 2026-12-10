"""Проверка: влияют ли 187 спорных строк на метрику.

Если убрать их из обучения, меняется ли PR-AUC? Это замена ручной проверки:
экспертиза не нужна, нужен только повторный прогон.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RNG = 42

df = pd.read_csv(ROOT / "data" / "credit_card_fraud_detection_2026.csv")
df["dt"] = pd.to_datetime(df["transaction_datetime"])

DROP = ["transaction_id", "customer_id", "card_id", "merchant_id",
        "transaction_datetime", "dt", "is_fraud", "fraud_type",
        "fraud_amount_lost", "international_transaction", "high_risk_country",
        "card_present", "transaction_day_of_week", "is_weekend"]
CAT = ["merchant_category", "merchant_country", "transaction_channel",
       "device_type", "browser", "customer_gender", "customer_state",
       "email_domain"]
X = df.drop(columns=DROP).copy()
X["amount_log"] = np.log1p(X["transaction_amount"])
X = X.drop(columns=["transaction_amount"])
X["hour_sin"] = np.sin(2 * np.pi * df["transaction_hour"] / 24)
X["hour_cos"] = np.cos(2 * np.pi * df["transaction_hour"] / 24)
X["dow_true"] = df["dt"].dt.day_of_week
X["month"] = df["dt"].dt.month
for c in CAT:
    X[c] = X[c].astype("category").cat.codes
cat_idx = [X.columns.get_loc(c) for c in CAT]
y = df["is_fraud"].values

# те же 187 строк, что и в label_audit_candidates.csv
f = df[df.is_fraud == 1]
bad = set(f[(f.fraud_type == "Card-Present") & (f.card_present == 0)].transaction_id)
bad |= set(f[(f.fraud_type == "Card-Not-Present") & (f.card_present == 1)].transaction_id)
bad |= set(f[(f.used_chip == 1) & (f.used_pin == 1) & (f.card_present == 1)].transaction_id)
mask_bad = df["transaction_id"].isin(bad).values
print("спорных строк:", int(mask_bad.sum()))

idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=0.25, stratify=y, random_state=RNG)


def run(train_idx, label):
    m = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0,
        categorical_features=cat_idx, random_state=RNG)
    m.fit(X.iloc[train_idx], y[train_idx])
    p = m.predict_proba(X.iloc[te])[:, 1]
    ap = average_precision_score(y[te], p)
    print(f"{label:35s} PR-AUC={ap:.4f}  (train={len(train_idx)})")
    return ap


run(tr, "со всеми данными")
run(tr[~mask_bad[tr]], "без 187 спорных строк")
# отдельно: не только убрать из train, но и измерить на "чистом" тесте
te_clean = te[~mask_bad[te]]
m = HistGradientBoostingClassifier(
    max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0,
    categorical_features=cat_idx, random_state=RNG)
m.fit(X.iloc[tr[~mask_bad[tr]]], y[tr[~mask_bad[tr]]])
p = m.predict_proba(X.iloc[te_clean])[:, 1]
print(f"{'тест без спорных строк':35s} "
      f"PR-AUC={average_precision_score(y[te_clean], p):.4f} "
      f"(test={len(te_clean)})")
