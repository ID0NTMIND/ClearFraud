"""Числа для README: категории, противоречия в разметке, bootstrap CI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "credit_card_fraud_detection_2026.csv")
df["dt"] = pd.to_datetime(df["transaction_datetime"])
base = df.is_fraud.mean()
f = df[df.is_fraud == 1]
n = df[df.is_fraud == 0]

print("=== категории: доля фрода ===")
g = df.groupby("merchant_category")["is_fraud"].agg(["mean", "sum", "size"])
print(g.sort_values("mean", ascending=False).round(4).to_string())

print("\n=== страны: доля фрода ===")
g = df.groupby("merchant_country")["is_fraud"].agg(["mean", "sum", "size"])
print(g.sort_values("mean", ascending=False).round(4).to_string())

print("\n=== каналы ===")
print(df.groupby("transaction_channel")["is_fraud"].agg(["mean", "size"]).round(4).to_string())

print("\n=== корреляции с is_fraud (топ) ===")
num = df.select_dtypes(include=np.number).drop(columns=["is_fraud", "fraud_amount_lost"])
print(num.corrwith(df.is_fraud).abs().sort_values(ascending=False).head(10).round(4).to_string())

print("\n=== противоречия fraud_type vs card_present ===")
print(pd.crosstab(f.fraud_type, f.card_present).to_string())
print("Card-Present fraud с card_present=0:",
      int(((f.fraud_type == "Card-Present") & (f.card_present == 0)).sum()))
print("CNP fraud с card_present=1:",
      int(((f.fraud_type == "Card-Not-Present") & (f.card_present == 1)).sum()))

print("\n=== фрод с максимально 'безопасными' признаками ===")
safe = f[(f.used_chip == 1) & (f.used_pin == 1) & (f.card_present == 1)]
print("chip+pin+present fraud:", len(safe))
print("доля от всех фродов:", round(len(safe) / len(f), 4))
print("доля таких среди легитимных:",
      round(len(n[(n.used_chip == 1) & (n.used_pin == 1) & (n.card_present == 1)]) / len(n), 4))

print("\n=== фрод без единого риск-флага ===")
no_risk = f[(f.high_risk_country == 0) & (f.international_transaction == 0)
            & (f.used_chip == 1) & (f.transactions_last_1h <= 1)]
print("фрод с domestic+chip+нет velocity:", len(no_risk),
      f"({len(no_risk) / len(f):.1%} всех фродов)")

print("\n=== bootstrap 95% CI для PR-AUC (time split) ===")
z = np.load(ROOT / "reports" / "split_preds.npz")
for key in ["random stratified 75/25", "group by customer 75/25",
            "time split (last 25% days)"]:
    y = z[key + "|y"]; p = z[key + "|p"]
    rng = np.random.default_rng(0)
    aps = []
    for _ in range(300):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        aps.append(average_precision_score(y[i], p[i]))
    lo, hi = np.percentile(aps, [2.5, 97.5])
    print(f"{key:28s} AP={average_precision_score(y, p):.4f} "
          f"CI=[{lo:.4f}, {hi:.4f}]")

print("\n=== порог по бизнес-стоимости (time split) ===")
y = z["time split (last 25% days)|y"]; p = z["time split (last 25% days)|p"]
cost_fp = 150.0          # руб., стоимость разбора ложного алерта
loss_fn = 136.18 * 90     # руб., средний ущерб от пропущенного фрода (~$136)
print(f"cost_fp={cost_fp}, loss_fn={loss_fn:.0f} руб.")
rows = []
for t in np.linspace(0.01, 0.9, 90):
    pred = p >= t
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    rows.append((t, fp, fn, fp * cost_fp + fn * loss_fn))
best = min(rows, key=lambda r: r[3])
print("оптимум: thr=%.2f, FP=%d, FN=%d, cost=%.0f руб." % best)
for t in [0.05, 0.1, 0.2, 0.3, 0.5]:
    pred = p >= t
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    print(f"thr={t:.2f}: FP={fp:5d} FN={fn:4d} "
          f"cost={fp * cost_fp + fn * loss_fn:,.0f} руб.".replace(",", " "))
