"""Проверка потолка качества: univariate AP + CatBoost/LightGBM + learning curve.

Если более сильная модель и больше данных не поднимают PR-AUC,
значит ограничение в сигнале/разметке, а не в модели.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier, Pool
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
RNG = 42
df = pd.read_csv(ROOT / "data" / "credit_card_fraud_detection_2026.csv")
df["dt"] = pd.to_datetime(df["transaction_datetime"])


def section(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


DROP = ["transaction_id", "customer_id", "card_id", "merchant_id",
        "transaction_datetime", "dt", "is_fraud", "fraud_type",
        "fraud_amount_lost", "transaction_day_of_week", "is_weekend"]
CAT = ["merchant_category", "merchant_country", "transaction_channel",
       "device_type", "browser", "customer_gender", "customer_state",
       "email_domain"]
X = df.drop(columns=DROP).copy()
X["dow_true"] = df["dt"].dt.day_of_week
y = df["is_fraud"].values

section("A. UNIVARIATE PR-AUC (сила отдельных признаков)")
uni = []
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]):
        s = X[c].astype("category").cat.codes
    else:
        s = X[c].fillna(X[c].median())
    ap = average_precision_score(y, s)
    ap = max(ap, average_precision_score(y, -s))  # направление не важно
    uni.append((c, ap))
for c, ap in sorted(uni, key=lambda t: -t[1])[:15]:
    print(f"{c:30s} AP={ap:.4f}")
print(f"baseline AP (fraud rate) = {y.mean():.4f}")

section("B. CATBOOST vs LIGHTGBM (random 75/25)")
idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=0.25, stratify=y, random_state=RNG)
Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
ytr, yte = y[tr], y[te]
for c in CAT:
    Xtr[c] = Xtr[c].astype(str).fillna("NA")
    Xte[c] = Xte[c].astype(str).fillna("NA")
Xtr = Xtr.fillna(-999)
Xte = Xte.fillna(-999)

cb = CatBoostClassifier(iterations=600, learning_rate=0.05, depth=6,
                        l2_leaf_reg=6, loss_function="Logloss",
                        eval_metric="PRAUC", random_seed=RNG, verbose=False,
                        cat_features=CAT)
cb.fit(Xtr, ytr, eval_set=Pool(Xte, yte, cat_features=CAT),
       use_best_model=True, verbose=False)
p_cb = cb.predict_proba(Xte)[:, 1]
print(f"CatBoost   PR-AUC={average_precision_score(yte, p_cb):.4f}")
cb_pr = float(average_precision_score(yte, p_cb))

lgbm = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                          min_child_samples=40, reg_lambda=1.0,
                          random_state=RNG, verbose=-1, cat_smooth=20)
Xtr_l = Xtr.copy()
Xte_l = Xte.copy()
for c in CAT:
    Xtr_l[c] = Xtr_l[c].astype("category")
    Xte_l[c] = Xte_l[c].astype("category")
lgbm.fit(Xtr_l, ytr, categorical_feature=CAT)
p_lgb = lgbm.predict_proba(Xte_l)[:, 1]
print(f"LightGBM   PR-AUC={average_precision_score(yte, p_lgb):.4f}")
lgb_pr = float(average_precision_score(yte, p_lgb))

section("C. LEARNING CURVE (LightGBM): потолок по данным")
sizes = [0.1, 0.2, 0.35, 0.5, 0.7, 1.0]
lc = []
for s in sizes:
    n = int(len(Xtr) * s)
    l = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                           min_child_samples=40, reg_lambda=1.0,
                           random_state=RNG, verbose=-1)
    l.fit(Xtr_l.iloc[:n], ytr[:n], categorical_feature=CAT)
    p = l.predict_proba(Xte_l)[:, 1]
    ap = average_precision_score(yte, p)
    lc.append([n, float(ap)])
    print(f"train={s:4.0%} ({n:6d} rows)  PR-AUC={ap:.4f}")

import json
(ROOT / "reports" / "ceiling.json").write_text(json.dumps(
    {"catboost_pr_auc": cb_pr, "lightgbm_pr_auc": lgb_pr,
     "learning_curve": lc}, indent=2), encoding="utf-8")

section("D. ВАЖНОСТЬ ПРИЗНАКОВ (CatBoost, top-20)")
imp = pd.Series(cb.get_feature_importance(), index=Xtr.columns).sort_values(ascending=False)
print(imp.head(20).round(2).to_string())
print("\nсумма важности топ-5:", round(imp.head(5).sum(), 1))

section("E. СКОР ПО ФРОД-ТИПАМ (CatBoost)")
for t in ["Card-Not-Present", "Account-Takeover", "Synthetic-Identity", "Card-Present"]:
    m = (df.iloc[te]["fraud_type"] == t).values
    if m.sum():
        print(f"{t:20s} n={m.sum():4d}  mean p={p_cb[m].mean():.3f}  "
              f"median p={np.median(p_cb[m]):.3f}")
