"""Второй проход аудита: согласованность признаков, избыточность,
потенциальные утечки и оценка шума разметки."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "credit_card_fraud_detection_2026.csv")
df["dt"] = pd.to_datetime(df["transaction_datetime"])


def section(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


section("A. СОГЛАСОВАННОСТЬ ДУБЛИРУЮЩИХ ПРИЗНАКОВ")

print("1) international_transaction vs merchant_country != USA")
calc = (df["merchant_country"] != "USA").astype(int)
print(pd.crosstab(df["international_transaction"], calc, margins=True).to_string())
print("match rate:", round((df["international_transaction"] == calc).mean(), 4))

print("\n2) high_risk_country vs merchant_country in {Russia,Nigeria,Romania,China}")
hr = df["merchant_country"].isin(["Russia", "Nigeria", "Romania", "China"]).astype(int)
print(pd.crosstab(df["high_risk_country"], hr, margins=True).to_string())
print("countries flagged as high risk:")
print(df.loc[df.high_risk_country == 1, "merchant_country"].value_counts().to_string())

print("\n3) card_present vs transaction_channel / device_type")
print(pd.crosstab(df["transaction_channel"], [df["card_present"], df["device_type"]],
                  margins=True).to_string())

print("\n4) is_weekend vs transaction_day_of_week")
print(pd.crosstab(df["transaction_day_of_week"], df["is_weekend"]).to_string())

print("\n5) transaction_hour vs datetime.hour")
print("mismatch:", int((df["transaction_hour"] != df["dt"].dt.hour).sum()))

print("\n6) transaction_day_of_week vs datetime.day_name()")
print("mismatch:", int((df["transaction_day_of_week"] != df["dt"].dt.day_name()).sum()))

section("B. СТАТИЧНОСТЬ ПРОФИЛЕЙ")
for col in ["customer_age", "customer_gender", "customer_state",
            "credit_limit", "credit_score", "num_cards_held",
            "account_age_days", "email_domain"]:
    n = df.groupby("customer_id")[col].nunique()
    print(f"{col:20s} customers with >1 unique value: {(n > 1).sum():5d} "
          f"({(n > 1).mean():.1%})")

print("\ncard_id <-> customer_id 1:1:",
      df.groupby("customer_id")["card_id"].nunique().max() == 1 and
      df.groupby("card_id")["customer_id"].nunique().max() == 1)

for col in ["merchant_category", "merchant_country"]:
    n = df.groupby("merchant_id")[col].nunique()
    print(f"{col:20s} merchants with >1 unique value: {(n > 1).sum()}")

section("C. СОГЛАСОВАННОСТЬ VELOCITY-ПРИЗНАКОВ С ИСТОРИЕЙ")
d = df.sort_values(["customer_id", "dt"]).copy()
g = d.groupby("customer_id")

d["gap_h"] = g["dt"].diff().dt.total_seconds() / 3600
d["prev_amt"] = g["transaction_amount"].shift()

print("days_since_last_transaction (заявленный) vs фактический gap в днях:")
print(d[["days_since_last_transaction", "gap_h"]].describe().to_string())
print("corr:", round(d["days_since_last_transaction"].corr(d["gap_h"] / 24), 4))
print("exact match (abs diff < 0.01d):",
      round((d["days_since_last_transaction"] - d["gap_h"] / 24).abs().lt(0.01).mean(), 4))

print("\namount_last_1h vs сумма предыдущих транзакций за час:")
print("corr:", round(d["amount_last_1h"].corr(
    d["transactions_last_1h"] * d["avg_transaction_amount_30d"]), 4))

print("\nrow order: sorted by customer?", bool(df["customer_id"].is_monotonic_increasing))
print("first rows by customer (gap shortcuts):")
print(d[["customer_id", "dt", "days_since_last_transaction", "transactions_last_24h"]].head(8).to_string())

section("D. ИЗБЫТОЧНОСТЬ ТАРГЕТОВ (УТЕЧКА ДЛЯ MULTICLASS)")
print(pd.crosstab(df["fraud_type"], df["card_present"], margins=True).to_string())
print()
print(df.groupby("fraud_type")[["account_age_days", "used_chip", "international_transaction"]].
      mean().round(2).to_string())
print("\nfraud_type x email_domain:")
print(pd.crosstab(df["fraud_type"], df["email_domain"]).to_string())

section("E. ТЕМПОРАЛЬНАЯ СТАБИЛЬНОСТЬ (для стратегии валидации)")
m = df.groupby(df["dt"].dt.to_period("M")).agg(
    n=("is_fraud", "size"), fraud_rate=("is_fraud", "mean"),
    hr_share=("high_risk_country", "mean"),
    intl_share=("international_transaction", "mean"),
    avg_amount=("transaction_amount", "mean"))
print(m.round(4).to_string())

print("\nfraud rate by day-of-week:")
print(df.groupby("transaction_day_of_week")["is_fraud"].mean().round(4).to_string())

print("\ntransactions per day:")
per_day = df.groupby(df["dt"].dt.date).size()
print(per_day.describe().to_string())

section("F. КОНЦЕНТРАЦИЯ ФРОДА")
for col in ["merchant_id", "customer_id", "merchant_category",
            "merchant_country", "customer_state"]:
    vc = df[df.is_fraud == 1][col].value_counts()
    print(f"{col}: max frauds on one id = {vc.max()}, "
          f"top-10 share = {vc.head(10).sum() / len(df[df.is_fraud == 1]):.2%}")

top_m = df.groupby("merchant_id")["is_fraud"].agg(["sum", "count"])
top_m["rate"] = top_m["sum"] / top_m["count"]
print("\ntop-10 merchants by fraud count:")
print(top_m.sort_values("sum", ascending=False).head(10).to_string())

section("G. ОЦЕНКА ШУМА РАЗМЕТКИ: ПЕРЕСЕЧЕНИЕ РИСК-ПРОФИЛЕЙ")
risk_cols = ["high_risk_country", "international_transaction", "used_chip",
             "used_pin", "card_present"]
df["risk_score"] = (df["high_risk_country"] * 2
                    + df["international_transaction"]
                    + (1 - df["used_chip"])
                    + (1 - df["used_pin"])
                    + (1 - df["card_present"]))
print(pd.crosstab(df["risk_score"], df["is_fraud"], normalize="index").round(4).to_string())
print("\ncounts:")
print(pd.crosstab(df["risk_score"], df["is_fraud"], margins=True).to_string())

section("H. ПРИЗНАКИ, ПОХОЖИЕ НА ПОСТОРОННИЕ АРТЕФАКТЫ СИНТЕТИКИ")
print("distance_from_home_km quantiles:")
print(df["distance_from_home_km"].quantile([0, .01, .05, .25, .5, .75, .95, .99, 1]).round(1).to_string())
print("\nshare distance_from_home > 1000 km:", round((df["distance_from_home_km"] > 1000).mean(), 3))
print("share transaction_amount > 1000:", round((df["transaction_amount"] > 1000).mean(), 4))
print("seconds distribution:", df["dt"].dt.second.value_counts().head(3).to_dict())
print("unique seconds:", df["dt"].dt.second.nunique())
