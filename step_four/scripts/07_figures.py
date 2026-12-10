"""Визуализации для EDA-раздела README. Выход: reports/figures/*.png"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "figure.autolayout": True,
})
C0, C1 = "#3b6ea5", "#c0392b"

df = pd.read_csv(ROOT / "data" / "credit_card_fraud_detection_2026.csv")
df["dt"] = pd.to_datetime(df["transaction_datetime"])
base = df["is_fraud"].mean()


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# 1. Баланс классов
fig, ax = plt.subplots(figsize=(5, 3.2))
vc = df["is_fraud"].value_counts().sort_index()
bars = ax.bar(["Легитимные\n(97.9%)", "Фрод\n(2.1%)"], vc.values, color=[C0, C1])
ax.set_yscale("log")
ax.set_ylabel("Транзакций (log)")
for b, v in zip(bars, vc.values):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,}".replace(",", " "),
            ha="center", fontsize=10)
ax.set_title("Дисбаланс классов: 1 : 48")
save(fig, "01_class_balance.png")

# 2. Сумма транзакции по классам
fig, ax = plt.subplots(figsize=(6, 3.2))
bins = np.logspace(np.log10(0.5), np.log10(15000), 50)
ax.hist(df.loc[df.is_fraud == 0, "transaction_amount"], bins=bins, density=True,
        alpha=0.55, label="Легитимные", color=C0)
ax.hist(df.loc[df.is_fraud == 1, "transaction_amount"], bins=bins, density=True,
        alpha=0.55, label="Фрод", color=C1)
ax.set_xscale("log")
ax.set_xlabel("Сумма транзакции, $ (log)")
ax.set_ylabel("Плотность")
ax.set_title("Суммы почти не разделяют классы")
ax.legend()
save(fig, "02_amount_by_class.png")

# 3. Фрод по часам
g = df.groupby("transaction_hour")["is_fraud"].agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(g.index, g["mean"] * 100, color=[C1 if h in (1, 2, 3, 4) else C0
                                        for h in g.index])
ax.axhline(base * 100, ls="--", color="black", lw=1, label=f"базовый {base:.1%}")
ax.set_xlabel("Час суток")
ax.set_ylabel("Доля фрода, %")
ax.set_title("Ночные транзакции (01–04) — самый сильный временной сигнал")
ax.set_xticks(range(0, 24, 2))
ax.legend()
save(fig, "03_fraud_by_hour.png")

# 4. Фрод по категориям мерчантов
g = df.groupby("merchant_category")["is_fraud"].agg(["mean", "size"])
g = g.sort_values("mean")
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.barh(g.index, g["mean"] * 100, color=C0)
ax.axvline(base * 100, ls="--", color="black", lw=1)
ax.set_xlabel("Доля фрода, %")
ax.set_title("Категория мерчанта: Online Retail и Travel — лидеры")
for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
    ax.text(m * 100 + 0.05, i, f"{m:.1%} (n={n:,})".replace(",", " "), va="center", fontsize=8)
save(fig, "04_fraud_by_category.png")

# 5. Фрод по странам
g = df.groupby("merchant_country")["is_fraud"].agg(["mean", "size"])
g = g.sort_values("mean")
fig, ax = plt.subplots(figsize=(7, 5))
colors = [C1 if c in ("China", "Nigeria", "Russia", "Romania") else C0
          for c in g.index]
ax.barh(g.index, g["mean"] * 100, color=colors)
ax.axvline(base * 100, ls="--", color="black", lw=1)
ax.set_xlabel("Доля фрода, %")
ax.set_title("Страна мерчанта: high-risk страны дают ×5.4")
save(fig, "05_fraud_by_country.png")

# 6. Прочие риск-факторы
fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
factors = [
    ("Возраст счёта", pd.cut(df["account_age_days"], [-1, 90, 365, 10**6],
                            labels=["<90 дн", "90–365", ">365"]), ["<90 дн", "90–365", ">365"]),
    ("Транзакций за 1 ч", pd.cut(df["transactions_last_1h"], [-1, 0, 2, 10**6],
                                 labels=["0", "1–2", "3+"]), ["0", "1–2", "3+"]),
    ("Сумма / средняя за 30 дн", pd.cut(df["amount_vs_avg_ratio"], [-1, 1, 3, 10, 10**6],
                                        labels=["≤1", "1–3", "3–10", ">10"]),
     ["≤1", "1–3", "3–10", ">10"]),
    ("EMV-чип", df["used_chip"].map({0: "нет", 1: "есть"}), ["нет", "есть"]),
]
for ax, (title, s, order) in zip(axes, factors):
    gg = df.groupby(s, observed=True)["is_fraud"].mean().reindex(order)
    ax.bar(range(len(gg)), gg.values * 100, color=C0)
    ax.set_xticks(range(len(gg)))
    ax.set_xticklabels(gg.index, fontsize=8)
    ax.axhline(base * 100, ls="--", color="black", lw=1)
    ax.set_title(title, fontsize=9)
    ax.set_ylabel("Доля фрода, %" if ax is axes[0] else "")
    for i, v in enumerate(gg.values):
        ax.text(i, v * 100 + 0.1, f"{v:.1%}", ha="center", fontsize=8)
fig.suptitle("Риск-факторы из описания датасета воспроизводятся", y=1.02)
save(fig, "06_risk_factors.png")

# 7. Календарный баг
real = df["dt"].dt.day_name()
claim = df["transaction_day_of_week"]
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ct = pd.crosstab(real, claim).reindex(index=order, columns=order, fill_value=0)
fig, ax = plt.subplots(figsize=(6.6, 4.6))
im = ax.imshow(ct.values, cmap="Blues")
ax.set_xticks(range(7)); ax.set_xticklabels(order, rotation=45, ha="right")
ax.set_yticks(range(7)); ax.set_yticklabels(order)
ax.set_xlabel("transaction_day_of_week (в файле)")
ax.set_ylabel("реальный день из transaction_datetime")
for i in range(7):
    for j in range(7):
        if ct.values[i, j]:
            ax.text(j, i, f"{ct.values[i, j]:,}".replace(",", " "),
                    ha="center", va="center", fontsize=7,
                    color="white" if ct.values[i, j] > 8000 else "black")
ax.set_title("Календарные признаки не соответствуют timestamp (100% строк)")
ax.grid(False)
save(fig, "07_calendar_mismatch.png")

# 8. Velocity-признак против реальной истории
d = df.sort_values(["customer_id", "dt"]).copy()
d["gap_days_true"] = d.groupby("customer_id")["dt"].diff().dt.total_seconds() / 86400
sub = d.dropna(subset=["gap_days_true"]).sample(15000, random_state=1)
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.scatter(sub["gap_days_true"], sub["days_since_last_transaction"],
           s=3, alpha=0.25, color=C0)
lim = [0.01, 7000]
ax.plot(lim, lim, color=C1, lw=1, label="y = x")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Реальный интервал с прошлой транзакцией, дней (log)")
ax.set_ylabel("days_since_last_transaction (log)")
ax.set_title("Заявленный интервал не связан с историей (r = −0.002)")
ax.legend()
save(fig, "08_velocity_inconsistency.png")

# 9. Стабильность по месяцам
m = df.groupby(df["dt"].dt.month).agg(fraud=("is_fraud", "mean"),
                                      n=("is_fraud", "size"))
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(m.index, m["fraud"] * 100, "o-", color=C1)
ax.axhline(base * 100, ls="--", color="black", lw=1)
ax.set_xticks(range(1, 13))
ax.set_xlabel("Месяц 2026")
ax.set_ylabel("Доля фрода, %")
ax.set_title("Доля фрода стабильна (1.87–2.29%) — дрейфа нет")
save(fig, "09_fraud_by_month.png")

# 10. PR-кривые стратегий валидации
z = np.load(ROOT / "reports" / "split_preds.npz")
fig, ax = plt.subplots(figsize=(6, 4))
for key, color, ls in [("random stratified 75/25", C0, "-"),
                       ("group by customer 75/25", "#8e44ad", "-"),
                       ("time split (last 25% days)", C1, "-")]:
    y = z[key + "|y"]; p = z[key + "|p"]
    prec, rec, _ = precision_recall_curve(y, p)
    ap = average_precision_score(y, p)
    ax.plot(rec, prec, color=color, ls=ls, lw=1.6, label=f"{key} (AP={ap:.3f})")
ax.axhline(base, ls="--", color="black", lw=1, label=f"baseline {base:.3f}")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("PR-кривые: разные стратегии валидации")
ax.legend(fontsize=8)
save(fig, "10_pr_curves.png")

# 11. Кривая обучения
lc_path = ROOT / "reports" / "ceiling.json"
if lc_path.exists():
    lc = json.loads(lc_path.read_text())["learning_curve"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot([x[0] for x in lc], [x[1] for x in lc], "o-", color=C0)
    ax.axhline(0.25, ls="--", color=C1, lw=1, label="цель PR-AUC 0.25")
    ax.set_xlabel("Размер train, строк")
    ax.set_ylabel("PR-AUC на тесте")
    ax.set_title("Кривая обучения: качество ещё растёт с объёмом данных")
    ax.legend()
    save(fig, "11_learning_curve.png")

# 12. Связь числовых признаков с таргетом
num = df.select_dtypes(include=np.number).drop(columns=["is_fraud", "fraud_amount_lost"])
corr = num.corrwith(df["is_fraud"]).abs().sort_values().tail(15)
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.barh(corr.index, corr.values, color=C0)
ax.set_xlabel("|корреляция Пирсона| с is_fraud")
ax.set_title("Линейные связи слабые: нужны нелинейные модели")
save(fig, "12_corr_with_target.png")
