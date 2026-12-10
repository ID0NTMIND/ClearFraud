"""Оценка обучаемости, шума разметки и сравнение стратегий валидации.

Результаты -> reports/model_probe.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold, GroupKFold

ROOT = Path(__file__).resolve().parents[1]
RNG = 42
df = pd.read_csv(ROOT / "data" / "credit_card_fraud_detection_2026.csv")
df["dt"] = pd.to_datetime(df["transaction_datetime"])


def section(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


section("A. ПРОВЕРКА ГИПОТЕЗЫ О СДВИГЕ day_of_week")
real = df["dt"].dt.day_of_week
names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
claim = df["transaction_day_of_week"].map({n: i for i, n in enumerate(names)})
shift = (claim - real) % 7
print("распределение сдвига (claim - real) mod 7:")
print(shift.value_counts(normalize=True).sort_index().round(4).to_string())
print("\nсдвиг по месяцам (доля сдвига -2):")
print(((shift == 5).groupby(df["dt"].dt.month).mean()).round(3).to_string())

section("B. ПРИЗНАКИ ДЛЯ МОДЕЛИ")
DROP = ["transaction_id", "customer_id", "card_id", "merchant_id",
        "transaction_datetime", "dt", "is_fraud", "fraud_type",
        "fraud_amount_lost",
        # полные дубликаты других признаков
        "international_transaction", "high_risk_country", "card_present",
        "is_weekend", "transaction_day_of_week"]
CAT = ["merchant_category", "merchant_country", "transaction_channel",
       "device_type", "browser", "customer_gender", "customer_state",
       "email_domain"]
X = df.drop(columns=DROP).copy()
X["amount_log"] = np.log1p(X["transaction_amount"])
X = X.drop(columns=["transaction_amount"])
X["hour_sin"] = np.sin(2 * np.pi * df["transaction_hour"] / 24)
X["hour_cos"] = np.cos(2 * np.pi * df["transaction_hour"] / 24)
X["dow"] = df["dt"].dt.day_of_week          # исправленный день недели
X["month"] = df["dt"].dt.month
X["days_since_tx_log"] = np.log1p(X["days_since_last_transaction"])
for c in CAT:
    X[c] = X[c].astype("category").cat.codes
cat_idx = [X.columns.get_loc(c) for c in CAT]
y = df["is_fraud"].values
print("features:", X.shape[1], "| categorical:", len(CAT))


def fit_eval(tr, te, label):
    model = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0,
        categorical_features=cat_idx, random_state=RNG)
    model.fit(X.iloc[tr], y[tr])
    p = model.predict_proba(X.iloc[te])[:, 1]
    pr = average_precision_score(y[te], p)
    roc = roc_auc_score(y[te], p)
    # F1 при лучшем пороге
    best = max((f1_score(y[te], (p >= t).astype(int)), t)
               for t in np.quantile(p, np.linspace(0.9, 0.999, 50)))
    # топ-1% и топ-5% по скору
    k1 = max(1, int(0.01 * len(te)))
    top = np.argsort(-p)[:k1]
    print(f"{label:28s} PR-AUC={pr:.4f}  ROC-AUC={roc:.4f}  "
          f"F1*={best[0]:.4f}@thr={best[1]:.3f}  "
          f"precision@1%={y[te][top].mean():.4f}")
    preds[label] = dict(y=y[te].tolist(), p=p.tolist())
    return dict(label=label, pr_auc=float(pr), roc_auc=float(roc),
                f1=float(best[0]), threshold=float(best[1]),
                precision_at_1pct=float(y[te][top].mean()), n_test=int(len(te)))


results = []
preds = {}
section("C. СТРАТЕГИИ ВАЛИДАЦИИ")
idx = np.arange(len(df))

# 1) random stratified
from sklearn.model_selection import train_test_split
tr, te = train_test_split(idx, test_size=0.25, stratify=y, random_state=RNG)
results.append(fit_eval(tr, te, "random stratified 75/25"))

# 2) group by customer
from sklearn.model_selection import GroupShuffleSplit
gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RNG)
tr, te = next(gss.split(idx, y, groups=df["customer_id"]))
results.append(fit_eval(tr, te, "group by customer 75/25"))

# 3) time split: последние 3 месяца
cut = df["dt"].quantile(0.75)
tr = idx[(df["dt"] <= cut).values]
te = idx[(df["dt"] > cut).values]
results.append(fit_eval(tr, te, "time split (last 25% days)"))

section("D. СТАБИЛЬНОСТЬ 5-FOLD (random vs group)")
for name, splitter, groups in [
    ("stratified 5-fold", StratifiedKFold(5, shuffle=True, random_state=RNG), None),
    ("group 5-fold by customer", GroupKFold(5), df["customer_id"]),
]:
    scores = []
    for tr, te in splitter.split(idx, y, groups):
        m = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=1.0,
            categorical_features=cat_idx, random_state=RNG)
        m.fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        scores.append(average_precision_score(y[te], p))
    print(f"{name:28s} PR-AUC mean={np.mean(scores):.4f} "
          f"std={np.std(scores):.4f} min={np.min(scores):.4f} "
          f"max={np.max(scores):.4f}")

section("E. КАНДИДАТЫ НА ПЕРЕРАЗМЕТКУ (модель уверена, а метка против)")
model = HistGradientBoostingClassifier(
    max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0,
    categorical_features=cat_idx, random_state=RNG)
tr, te = train_test_split(idx, test_size=0.25, stratify=y, random_state=RNG)
model.fit(X.iloc[tr], y[tr])
p = model.predict_proba(X.iloc[te])[:, 1]
test = df.iloc[te].copy()
test["p"] = p
fraud_low = test[(test.is_fraud == 1)].nsmallest(15, "p")
legit_high = test[(test.is_fraud == 0)].nlargest(15, "p")
cols = ["p", "is_fraud", "fraud_type", "transaction_amount", "merchant_category",
        "merchant_country", "account_age_days", "transactions_last_1h",
        "used_chip", "used_pin", "transaction_channel"]
print("\n15 фродов с минимальным скором (возможны FN / шум в метке):")
print(fraud_low[cols].round(3).to_string(index=False))
print("\n15 легитимных с максимальным скором (возможны FP / пропущенный фрод):")
print(legit_high[cols].round(3).to_string(index=False))
print(f"\nфродов с p<0.05: {(test[test.is_fraud==1].p<0.05).sum()} "
      f"из {int(test.is_fraud.sum())}")
print(f"легитимных с p>0.95: {(test[test.is_fraud==0].p>0.95).sum()} "
      f"из {int((test.is_fraud==0).sum())}")

(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "model_probe.json").write_text(
    json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
np.savez(ROOT / "reports" / "split_preds.npz",
         **{f"{k}|y": np.array(v["y"]) for k, v in preds.items()},
         **{f"{k}|p": np.array(v["p"]) for k, v in preds.items()})
print("\nsaved reports/model_probe.json")
