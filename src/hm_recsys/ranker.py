"""Two-stage recommender: the team's models suggest products, a trained model orders them.

Extension added after the group project. It reuses the models of Members 2, 3 and 4 as
candidate generators and does not change them.

Stage 1 (candidates): each generator suggests ``n_candidates`` products per customer.
Stage 2 (ranking): a LightGBM LambdaRank model scores every (customer, product) pair.

How leakage is avoided: the ranker learns from "label weeks". For each one, the generators and
all features see only purchases made before that week, and the label is what was bought in it.
"""
from __future__ import annotations

from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd

from .base import Recommender
from .baselines import BuyAgainRecommender, NewCustomerRecommender
from .collaborative import ItemItemCF
from .content import ContentBasedRecommender
from .hybrid import SwitchingHybrid

TREND_WEEKS = 2


def default_generators() -> dict[str, Callable[[], Recommender]]:
    """The team's models with the settings chosen in notebooks 02 to 05."""
    return {
        "content": lambda: ContentBasedRecommender(
            recency_half_life_days=3, candidate_weeks=1, popularity_weight=0.4,
            exclude_purchased=False, fallback=NewCustomerRecommender(weeks=TREND_WEEKS)),
        "buy_again": lambda: BuyAgainRecommender(fallback=NewCustomerRecommender(weeks=TREND_WEEKS)),
        "trending": lambda: NewCustomerRecommender(weeks=TREND_WEEKS),
        "item_item": lambda: ItemItemCF(n_neighbors=100),
    }


class _Snapshot:
    """Everything known at one point in time: fitted generators and feature tables.

    It only receives the purchases made up to that point, so no feature can use later ones.
    """

    def __init__(self, history, articles, customers, generators, n_candidates):
        self.n_candidates = n_candidates
        self.generators = {name: make().fit(history, articles, customers)
                           for name, make in generators.items()}
        end = history["t_dat"].max()
        h = history.assign(days=(end - history["t_dat"]).dt.days.astype("int32"))
        self.product = articles.drop_duplicates("article_id").set_index("article_id")["product_code"]
        h["product_code"] = h["article_id"].map(self.product)

        by_pair = h.groupby(["customer_id", "article_id"])
        self.pair = by_pair.agg(times_bought=("days", "size"),
                                days_since_bought=("days", "min")).reset_index()
        self.pair_product = (h.groupby(["customer_id", "product_code"]).size()
                             .rename("times_bought_product").reset_index())

        self.customer = h.groupby("customer_id").agg(
            customer_purchases=("days", "size"), customer_days_since=("days", "min"),
            customer_price=("price", "mean"))
        ages = customers.drop_duplicates("customer_id").set_index("customer_id")["age"]
        self.age = pd.to_numeric(ages, errors="coerce").astype("float32")

        by_item = h.groupby("article_id")
        self.item = by_item.agg(item_price=("price", "mean"), item_days_on_sale=("days", "max"))
        for days in (7, 14):
            buyers = h[h["days"] < days].groupby("article_id")["customer_id"].nunique()
            self.item[f"item_buyers_{days}d"] = buyers.reindex(self.item.index).fillna(0)
        previous = self.item["item_buyers_14d"] - self.item["item_buyers_7d"]
        self.item["item_trend"] = (self.item["item_buyers_7d"] + 1) / (previous + 1)

    def candidates(self, customer_ids: list[str]) -> pd.DataFrame:
        """One row per (customer, product), with the rank each generator gave it."""
        parts = []
        for name, model in self.generators.items():
            lists = model.recommend_all(customer_ids, k=self.n_candidates)
            sizes = [len(lists[c]) for c in customer_ids]
            parts.append(pd.DataFrame({
                "row": np.repeat(np.arange(len(customer_ids)), sizes),
                "article_id": np.concatenate([np.asarray(lists[c], dtype="int64") for c in customer_ids]),
                "generator": name,
                "rank": np.concatenate([np.arange(1, n + 1) for n in sizes]),
            }))
        long = pd.concat(parts, ignore_index=True)
        wide = long.pivot(index=["row", "article_id"], columns="generator", values="rank")
        wide = wide.reindex(columns=list(self.generators)).add_prefix("rank_").astype("float32")
        wide = wide.reset_index()
        wide["customer_id"] = np.asarray(customer_ids, dtype=object)[wide["row"]]
        return wide

    def features(self, customer_ids: list[str]) -> pd.DataFrame:
        df = self.candidates(customer_ids)
        ranks = df.filter(like="rank_")
        df["best_rank"] = ranks.min(axis=1)
        df["n_generators"] = ranks.notna().sum(axis=1)

        df["product_code"] = df["article_id"].map(self.product)
        df = df.merge(self.pair, on=["customer_id", "article_id"], how="left")
        df = df.merge(self.pair_product, on=["customer_id", "product_code"], how="left")
        df = df.join(self.item, on="article_id").join(self.customer, on="customer_id")
        df["age"] = df["customer_id"].map(self.age)
        for col in ("times_bought", "times_bought_product", "customer_purchases"):
            df[col] = df[col].fillna(0)
        df["price_vs_usual"] = df["item_price"] / df["customer_price"]
        return df.sort_values(["row", "article_id"], ignore_index=True)


class CandidateRanker(Recommender):
    """Orders the candidates of several recommenders with a LightGBM LambdaRank model.

    Parameters
    ----------
    generators : name -> function that returns an unfitted ``Recommender``.
    n_candidates : products requested from each generator per customer.
    label_weeks : how many of the last training weeks are used as labels.
    params : LightGBM settings that replace the defaults.
    max_label_customers : random sample of buyers used per label week, to save time. ``None`` = all.
    batch_size : customers scored at once; lower it if memory runs out.
    """
    name = "candidate_ranker"

    def __init__(self, generators: dict[str, Callable[[], Recommender]] | None = None,
                 n_candidates: int = 50, label_weeks: int = 2, params: dict | None = None,
                 max_label_customers: int | None = 30_000, batch_size: int = 10_000):
        if label_weeks < 1 or n_candidates < 1:
            raise ValueError("label_weeks and n_candidates must be at least 1.")
        self.generators = generators
        self.n_candidates = n_candidates
        self.label_weeks = label_weeks
        self.params = params or {}
        self.max_label_customers = max_label_customers
        self.batch_size = batch_size

    def _snapshot(self, history, articles, customers) -> _Snapshot:
        return _Snapshot(history, articles, customers, self.generators or default_generators(),
                         self.n_candidates)

    def _training_rows(self, snapshot: _Snapshot, bought: pd.DataFrame):
        """Labelled candidates for the customers who bought in the label week."""
        bought = bought[["customer_id", "article_id"]].drop_duplicates()
        ids = sorted(bought["customer_id"].unique())
        if self.max_label_customers is not None and len(ids) > self.max_label_customers:
            rng = np.random.default_rng(42)
            ids = sorted(rng.choice(ids, self.max_label_customers, replace=False).tolist())
        for start in range(0, len(ids), self.batch_size):
            df = snapshot.features(ids[start:start + self.batch_size])
            df = df.merge(bought.assign(label=1), on=["customer_id", "article_id"], how="left")
            df["label"] = df["label"].fillna(0).astype("int8")
            # a customer with no bought candidate teaches the ranker nothing about order
            yield df[df.groupby("row")["label"].transform("max") == 1]

    def fit(self, train, articles=None, customers=None):
        if articles is None or customers is None:
            raise ValueError("CandidateRanker needs the articles and customers tables")
        train = train[["t_dat", "customer_id", "article_id", "price"]].copy()
        train["t_dat"] = pd.to_datetime(train["t_dat"]).dt.normalize()
        train["customer_id"] = train["customer_id"].astype(str)
        customers = customers.assign(customer_id=customers["customer_id"].astype(str))

        end = train["t_dat"].max()
        rows, groups, self.label_periods_ = [], [], []
        for week in range(self.label_weeks, 0, -1):
            first = end - pd.Timedelta(days=7 * week - 1)
            last = first + pd.Timedelta(days=6)
            history = train[train["t_dat"] < first]
            if history.empty:
                raise ValueError("Not enough history before the first label week.")
            self.label_periods_.append((history["t_dat"].max(), first, last))
            snapshot = self._snapshot(history, articles, customers)
            for part in self._training_rows(snapshot, train[train["t_dat"].between(first, last)]):
                rows.append(part)
                groups.extend(part.groupby("row", sort=False).size().tolist())
        data = pd.concat(rows, ignore_index=True)
        if data.empty:
            raise ValueError("No candidate was bought in the label weeks, so there is nothing to learn.")

        self.features_ = [c for c in data.columns
                          if c not in ("row", "customer_id", "article_id", "product_code", "label")]
        settings = dict(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=31,
                        min_child_samples=100, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                        lambdarank_truncation_level=20, random_state=42, deterministic=True,
                        force_row_wise=True, verbose=-1)
        self.model_ = lgb.LGBMRanker(**{**settings, **self.params})
        self.model_.fit(data[self.features_].astype("float32"), data["label"], group=groups)

        self.snapshot_ = self._snapshot(train, articles, customers)
        self.trending_ = NewCustomerRecommender(weeks=TREND_WEEKS).fit(train, articles, customers)
        return self

    def recommend_all(self, customer_ids, k=12):
        ids = list(dict.fromkeys(str(c) for c in customer_ids))
        out = {}
        for start in range(0, len(ids), self.batch_size):
            batch = ids[start:start + self.batch_size]
            df = self.snapshot_.features(batch)
            df["score"] = self.model_.predict(df[self.features_].astype("float32"))
            df = df.sort_values(["row", "score", "article_id"], ascending=[True, False, True])
            top = df.groupby("row").head(k).groupby("row")["article_id"].agg(list)
            for row, customer_id in enumerate(batch):
                items = [int(i) for i in top.get(row, [])]
                if len(items) < k:
                    extra = [i for i in self.trending_.recommend(customer_id, 2 * k) if i not in items]
                    items += extra[:k - len(items)]
                out[customer_id] = items
        return out

    def recommend(self, customer_id, k=12):
        return self.recommend_all([customer_id], k)[str(customer_id)]

    def importance(self) -> pd.Series:
        """How much each feature improved the ranking during training (share of total gain)."""
        gain = pd.Series(self.model_.booster_.feature_importance("gain"), index=self.features_)
        return (gain / gain.sum()).sort_values(ascending=False)


def routed_ranker(ranker: CandidateRanker | None = None) -> SwitchingHybrid:
    """Customers with no purchases get the team's age-band trends. Everyone else gets the ranker."""
    ranker = ranker or CandidateRanker()
    return SwitchingHybrid(NewCustomerRecommender(weeks=TREND_WEEKS), ranker, ranker)
