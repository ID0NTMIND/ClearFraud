"""Третий проход: баг с day_of_week, гео-согласованность, near-duplicates,
и эмпирическая оценка шума разметки + сравнение стратегий валидации."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "credit_card_fraud_detection_2026.csv")
df["dt"] = pd.to_datetime(df["transaction_datetime"])


def section(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


section("A. БАГ day_of_week")
print("распределение заявленного дня недели для реального 'Thursday':")
map_check = pd.crosstab(df["dt"].dt.day_name(), df["transaction_day_of_week"])
print(map_check.to_string())
print("\nсдвиг: заявленный день = реальный + 1?")
shift = (df["dt"].dt.dayofweek + 1) % 7
names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
print("совпадение при сдвиге +1:",
      round((df["transaction_day_of_week"] == np.array(names)[shift]).mean(), 4))
print("совпадение без сдвига:",
      round((df["transaction_day_of_week"] == df["dt"].dt.day_name()).mean(), 4))

section("B. ГЕО-СОГЛАСОВАННОСТЬ")
print("distance_from_home_km по international_transaction:")
print(df.groupby("international_transaction")["distance_from_home_km"]
      .describe().round(1).to_string())
print("\ncorr(distance_from_home, international):",
      round(df["distance_from_home_km"].corr(df["international_transaction"]), 4))
print("\nдоля транзакций 'дома' (<=50 км) среди международных:",
      round((df.loc[df.international_transaction == 1, "distance_from_home_km"] <= 50).mean(), 3))

section("C. FRAUD AMOUNT VS TRANSACTION AMOUNT")
sub = df[df.is_fraud == 1]
print("corr(fraud_amount_lost, transaction_amount):",
      round(sub["fraud_amount_lost"].corr(sub["transaction_amount"]), 4))
print("ratio describe:")
print((sub["fraud_amount_lost"] / sub["transaction_amount"]).describe().round(3).to_string())

section("D. ДРУГИЕ ПРЕДИКТОРЫ: ЧАРДЖБЭКИ / ДЕКЛАЙНЫ")
for col in ["num_chargebacks_ever", "num_declined_last_30d"]:
    g = df.groupby(col)["is_fraud"].agg(["mean", "size"])
    print(f"\n{col}:")
    print(g.round(4).to_string())

section("E. NEAR-DUPLICATE КОНФЛИКТЫ РАЗМЕТКИ")
keysets = {
    "customer+amount+category+hour": ["customer_id", "transaction_amount",
                                      "merchant_category", "transaction_hour"],
    "customer+amount+day": ["customer_id", "transaction_amount", "dt_day"],
    "customer+merchant+amount": ["customer_id", "merchant_id", "transaction_amount"],
}
df["dt_day"] = df["dt"].dt.date
for name, keys in keysets.items():
    grp = df.groupby(keys, dropna=False)["is_fraud"].agg(["nunique", "size"])
    conflict = grp[(grp["nunique"] > 1)]
    print(f"{name}: groups={len(grp)}, conflicting={len(conflict)}, "
          f"rows involved={int(conflict['size'].sum())}")

section("F. ЕСТЬ ЛИ КЛИЕНТЫ С ОДНОЙ ТРАНЗАКЦИЕЙ")
n_tx = df.groupby("customer_id")["is_fraud"].agg(["size", "sum"])
print(pd.crosstab(n_tx["size"], n_tx["sum"]).iloc[:8, :6].to_string())
