"""Check the ranker on several earlier weeks, with and without the new-customer route.

Each fold hides one week inside the training period, fits on everything before it and scores
the hidden week. The test week is never loaded. Results go to ``reports/backtest_results.json``.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from hm_recsys.baselines import BuyAgainRecommender, NewCustomerRecommender
from hm_recsys.data import PROCESSED_DIR, RAW_DIR, assign_segments
from hm_recsys.evaluation import (average_precision_at_k, catalog_coverage, gini_index,
                                  intra_list_diversity, recall_at_k)
from hm_recsys.hybrid import SwitchingHybrid, WeightedHybrid
from hm_recsys.ranker import TREND_WEEKS, CandidateRanker, default_generators, routed_ranker

OUT = Path(__file__).resolve().parents[1] / "reports" / "backtest_results.json"
FOLDS = 4
CUSTOMERS_PER_FOLD = 20_000
SEED = 42
WORKERS = 2  # each fold needs several GB of memory


def team_hybrid():
    """The final system from notebook 05."""
    new = NewCustomerRecommender(weeks=TREND_WEEKS)
    buy_again = BuyAgainRecommender(fallback=NewCustomerRecommender(weeks=TREND_WEEKS))
    mixed = WeightedHybrid([default_generators()["content"](), buy_again], [0.5, 0.5])
    return SwitchingHybrid(new, mixed, mixed)


def run_fold(weeks_back: int) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Score one hidden week: average precision per customer, variety per model, candidate recall."""
    data = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    data["t_dat"] = pd.to_datetime(data["t_dat"])
    data["customer_id"] = data["customer_id"].astype(str)
    articles = pd.read_csv(RAW_DIR / "articles.csv", dtype={"article_id": "int64"})
    customers = pd.read_csv(RAW_DIR / "customers.csv", usecols=["customer_id", "age"])

    last = data["t_dat"].max().normalize() - pd.Timedelta(weeks=weeks_back)
    first = last - pd.Timedelta(days=6)
    history = data[data["t_dat"] < first]
    hidden = data[data["t_dat"].between(first, last)]
    ids = hidden["customer_id"].drop_duplicates()
    ids = ids.sample(n=min(CUSTOMERS_PER_FOLD, len(ids)), random_state=SEED).tolist()
    actual = hidden[hidden["customer_id"].isin(ids)].groupby("customer_id")["article_id"].agg(set)

    routed = routed_ranker(CandidateRanker(label_weeks=2)).fit(history, articles, customers)
    models = {"Team hybrid": team_hybrid().fit(history, articles, customers),
              "Learned ranker": routed.regular_model,   # the same fitted model, without the route
              "Routed ranker": routed}
    table = pd.DataFrame({"week": first.date().isoformat(), "customer_id": ids,
                          "segment": assign_segments(history, pd.Series(ids)).astype(str)})
    on_sale = history["article_id"].nunique()
    variety = {}
    for name, model in models.items():
        lists = model.recommend_all(ids, k=12)
        table[name] = [average_precision_at_k(actual[c], lists[c]) for c in ids]
        variety[name] = {"coverage": catalog_coverage(lists, on_sale), "gini": gini_index(lists),
                         "diversity": intra_list_diversity(lists, articles)}

    # Share of purchases found anywhere in the candidates: the most any ranker could reach.
    found = {}
    for start in range(0, len(ids), 5_000):
        pairs = routed.regular_model.snapshot_.candidates(ids[start:start + 5_000])
        found.update(pairs.groupby("customer_id")["article_id"].agg(list))
    ceiling = recall_at_k(actual.to_dict(), found, k=max(map(len, found.values())))
    return table, pd.DataFrame(variety).T.rename_axis("model"), ceiling


def paired_interval(difference: pd.Series, draws: int = 2000) -> list[float]:
    """95% bootstrap interval for the mean difference, resampling customer rows."""
    rng = np.random.default_rng(SEED)
    values = difference.to_numpy()
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(draws)]
    return np.percentile(means, [2.5, 97.5]).tolist()


if __name__ == "__main__":
    with ProcessPoolExecutor(WORKERS) as pool:
        folds = list(pool.map(run_fold, range(FOLDS)))
    rows = pd.concat([table for table, _, _ in folds], ignore_index=True)
    variety = pd.concat([v for _, v, _ in folds]).groupby(level="model", sort=False).mean()
    ceiling = float(np.mean([c for _, _, c in folds]))
    names = ["Team hybrid", "Learned ranker", "Routed ranker"]
    by_week = rows.groupby("week")[names].mean()
    by_segment = rows.groupby("segment")[names].mean()
    gains = {}
    for name, base in [("Learned ranker", "Team hybrid"), ("Routed ranker", "Team hybrid"),
                       ("Routed ranker", "Learned ranker")]:
        diff = rows[name] - rows[base]
        gains[f"{name} vs {base}"] = {"mean": diff.mean(), "relative": diff.mean() / rows[base].mean(),
                                      "interval_95": paired_interval(diff),
                                      "weeks_better": int((by_week[name] > by_week[base]).sum())}
    print(f"MAP@12 by hidden week\n{by_week.round(4)}\n\nBy customer group\n{by_segment.round(4)}")
    print(json.dumps(gains, indent=2))
    print(f"\nVariety, average of the weeks\n{variety.round(4)}\n\nCandidate recall: {ceiling:.4f}")
    OUT.write_text(json.dumps({
        "customers_per_week": rows.groupby("week").size().to_dict(),
        "overall": rows[names].mean().to_dict(),
        "by_week": by_week.to_dict("index"), "by_segment": by_segment.to_dict("index"),
        "segment_sizes": rows["segment"].value_counts().to_dict(), "gains": gains,
        "variety": variety.to_dict("index"), "candidate_recall": ceiling}, indent=2))
