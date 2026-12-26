"""Train the two-stage ranker and compare it with the team's models on the real data.

Settings are chosen on the last training week. The test week is scored once, at the end.
Run ``scripts/prepare_data.py`` first. Results go to ``reports/ranker_results.json``.
"""
import json
import time
from pathlib import Path

import pandas as pd

from hm_recsys.baselines import BuyAgainRecommender, NewCustomerRecommender
from hm_recsys.data import RAW_DIR, assign_segments, load_split
from hm_recsys.evaluation import evaluate
from hm_recsys.hybrid import SwitchingHybrid, WeightedHybrid
from hm_recsys.ranker import TREND_WEEKS, CandidateRanker, default_generators

OUT = Path(__file__).resolve().parents[1] / "reports" / "ranker_results.json"
VAL_SEED = 42  # same validation customers as notebooks 04 and 05
SETTINGS = {
    "1 label week": dict(label_weeks=1),
    "2 label weeks": dict(label_weeks=2),
    "2 label weeks, larger trees": dict(label_weeks=2, params={"num_leaves": 63}),
}
METRICS = ["n_customers", "MAP@12", "Recall@12", "NDCG@12", "HitRate@12"]


def buy_again():
    return BuyAgainRecommender(fallback=NewCustomerRecommender(weeks=TREND_WEEKS))


def team_hybrid():
    """The final system from notebook 05."""
    mixed = WeightedHybrid([default_generators()["content"](), buy_again()], [0.5, 0.5])
    return SwitchingHybrid(NewCustomerRecommender(weeks=TREND_WEEKS), mixed, mixed)


def score(name, model, fit_on, target):
    start = time.perf_counter()
    model.fit(fit_on, articles, customers)
    ids = pd.Series(target["customer_id"].unique())
    segments = assign_segments(fit_on, ids)
    segments.index = ids
    table = evaluate(model, target, segments=segments)[METRICS]
    print(f"\n{name} ({time.perf_counter() - start:.0f} s)\n{table.round(4).to_string()}", flush=True)
    return table


train, test = load_split()
for df in (train, test):
    df["t_dat"] = pd.to_datetime(df["t_dat"])
    df["customer_id"] = df["customer_id"].astype(str)
articles = pd.read_csv(RAW_DIR / "articles.csv", dtype={"article_id": "int64"})
customers = pd.read_csv(RAW_DIR / "customers.csv", usecols=["customer_id", "age"])

print("== Validation week ==")
val_start = train["t_dat"].max().normalize() - pd.Timedelta(days=6)
fit_part, val_part = train[train["t_dat"] < val_start], train[train["t_dat"] >= val_start]
val_ids = val_part["customer_id"].drop_duplicates()
val_ids = val_ids.sample(n=min(20_000, len(val_ids)), random_state=VAL_SEED)
val_sample = val_part[val_part["customer_id"].isin(val_ids)]

validation = {"Team hybrid": score("Team hybrid", team_hybrid(), fit_part, val_sample)}
for name, setting in SETTINGS.items():
    validation[name] = score(name, CandidateRanker(**setting), fit_part, val_sample)
best = max(SETTINGS, key=lambda name: validation[name].loc["all", "MAP@12"])
print(f"\nChosen on validation: {best}")

print("\n== Test week ==")
ranker = CandidateRanker(**SETTINGS[best])
results = {
    "Buy again": score("Buy again", buy_again(), train, test),
    "Team hybrid": score("Team hybrid", team_hybrid(), train, test),
    "Learned ranker": score("Learned ranker", ranker, train, test),
}
importance = ranker.importance()
print(f"\nMost useful features\n{importance.head(10).round(3).to_string()}")

OUT.write_text(json.dumps({
    "chosen_setting": best,
    "validation": {name: table.to_dict("index") for name, table in validation.items()},
    "test": {name: table.to_dict("index") for name, table in results.items()},
    "feature_importance": importance.to_dict(),
}, indent=2))
print(f"\nSaved to {OUT}")
