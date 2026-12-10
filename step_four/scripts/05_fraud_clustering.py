"""Кластеризация фрода во времени и по мерчантам — влияет на выбор валидации."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "credit_card_fraud_detection_2026.csv")
df["dt"] = pd.to_datetime(df["transaction_datetime"])
df["day"] = df["dt"].dt.date
f = df[df.is_fraud == 1]
n = df[df.is_fraud == 0]

print("=== фрод по дням ===")
per_day_f = f.groupby("day").size()
per_day_all = df.groupby("day").size()
print("дней с фродом:", per_day_f.size, "из", per_day_all.size)
print("макс фродов в день:", per_day_f.max(), "| среднее:", round(per_day_f.mean(), 2))
print("топ-10 дней по числу фродов:")
print(per_day_f.nlargest(10).to_string())
print("\nожидаемое число фродов в день при независимости:",
      round(len(f) / per_day_all.size, 2))

print("\n=== фрод по мерчантам и дням (атаки) ===")
per_md = f.groupby(["merchant_id", "day"]).size()
print("пар (мерчант, день) с >=2 фродами:", int((per_md >= 2).sum()),
      "| максимум:", int(per_md.max()))
print(per_md.value_counts().sort_index().to_string())

print("\n=== интервалы между фродами у одного клиента ===")
fs = f.sort_values(["customer_id", "dt"])
gap = fs.groupby("customer_id")["dt"].diff().dt.total_seconds() / 3600
all_gap = df.sort_values(["customer_id", "dt"]).groupby("customer_id")["dt"].diff().dt.total_seconds() / 3600
print("фрод-интервалы: медиана %.1f ч, 25%% %.1f, 75%% %.1f" % (
    gap.median(), gap.quantile(.25), gap.quantile(.75)))
print("все интервалы: медиана %.1f ч, 25%% %.1f, 75%% %.1f" % (
    all_gap.median(), all_gap.quantile(.25), all_gap.quantile(.75)))

print("\n=== сколько фродов у клиента за 24ч ===")
fs = fs.reset_index(drop=True)
cnt = []
for _, g in fs.groupby("customer_id"):
    t = g["dt"].values
    for i in range(len(t)):
        cnt.append(int(((t >= t[i]) & (t < t[i] + np.timedelta64(24, "h"))).sum()))
print(pd.Series(cnt).value_counts().sort_index().to_string())

print("\n=== доля фрода по месяцам vs доля транзакций ===")
m_f = f.groupby(f["dt"].dt.month).size() / len(f)
m_all = df.groupby(df["dt"].dt.month).size() / len(df)
print(pd.DataFrame({"fraud_share": m_f, "txn_share": m_all,
                    "ratio": (m_f / m_all)}).round(4).to_string())
