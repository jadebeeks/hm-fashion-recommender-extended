"""Draw the README chart from the saved results in ``reports/``. Needs no Kaggle data."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "reports"
INK, MUTED, GRID, GREY, BLUE = "#191919", "#666666", "#e6e6e6", "#a3a3a3", "#257de0"
TRENDING = 0.0072  # test week, notebook 02

test = json.loads((REPORTS / "ranker_results.json").read_text())["test"]
weeks = json.loads((REPORTS / "backtest_results.json").read_text())["by_week"]

plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID})
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})

names = ["Trending now", "Buy again", "Team hybrid", "Learned ranker"]
scores = [TRENDING] + [test[name]["all"]["MAP@12"] for name in names[1:]]
bars = left.barh(names, scores, height=0.5, color=[GREY, GREY, GREY, BLUE])
left.bar_label(bars, labels=[f"{s:.4f}" for s in scores], padding=5, color=INK)
left.invert_yaxis()
left.set_xlim(0, 0.037)
left.set_xticks([])
left.tick_params(length=0)
left.spines[["top", "right", "bottom"]].set_visible(False)
left.set_title("Test week: the ranker scores 14% above the hybrid", loc="left", fontsize=12, weight="bold")
left.set_xlabel("MAP@12, 68,984 customers, 16 to 22 September 2020", loc="left")

labels = [pd.Timestamp(w).strftime("%-d %b") for w in weeks]
for name, label, color, offset in [("Routed ranker", "Ranker + new-customer route", BLUE, 9),
                                   ("Team hybrid", "Team hybrid", GREY, -17)]:
    values = [week[name] for week in weeks.values()]
    right.plot(labels, values, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=label)
    right.annotate(f"{values[-1]:.4f}", (len(values) - 1, values[-1]), (0, offset),
                   textcoords="offset points", ha="center", color=INK)
right.set_ylim(0, 0.036)
right.set_yticks([0, 0.01, 0.02, 0.03])
right.margins(x=0.08)
right.grid(axis="y", color=GRID, lw=1)
right.set_axisbelow(True)
right.tick_params(length=0)
right.spines[["top", "right", "left"]].set_visible(False)
right.legend(frameon=False, loc="lower left", labelcolor=INK)
right.set_title("Earlier weeks: it wins in all four", loc="left", fontsize=12, weight="bold")
right.set_xlabel("MAP@12 by week starting, 20,000 customers each", loc="left")

fig.tight_layout(w_pad=3)
fig.savefig(REPORTS / "figures" / "ranker_results.png", dpi=160, facecolor="white")
