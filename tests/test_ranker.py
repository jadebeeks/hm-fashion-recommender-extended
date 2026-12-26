"""Checks for the two-stage ranker on a small made-up shop. Run with: pytest"""
import numpy as np
import pandas as pd
import pytest

from hm_recsys.baselines import BuyAgainRecommender, NewCustomerRecommender, PopularityRecommender
from hm_recsys.evaluation import evaluate
from hm_recsys.ranker import TREND_WEEKS, CandidateRanker, _Snapshot, routed_ranker

GENERATORS = {
    "buy_again": lambda: BuyAgainRecommender(fallback=PopularityRecommender(weeks=2)),
    "trending": lambda: PopularityRecommender(weeks=2),
}
SMALL = {"n_estimators": 30, "min_child_samples": 5}


@pytest.fixture(scope="module")
def shop():
    """300 customers who mostly re-buy one favourite product. Popular products are noise."""
    rng = np.random.default_rng(0)
    n_items = 60
    articles = pd.DataFrame({"article_id": np.arange(100, 100 + n_items),
                             "product_code": np.arange(n_items) // 2})
    customers = pd.DataFrame({"customer_id": [f"c{i}" for i in range(300)],
                              "age": rng.integers(18, 70, 300).astype(float)})
    favourite = rng.integers(0, n_items, 300)
    rows = []
    for day in pd.date_range("2020-08-01", "2020-09-15"):
        for c in rng.choice(300, 60, replace=False):
            item = favourite[c] if rng.random() < 0.6 else min(int(rng.exponential(8)), n_items - 1)
            rows.append((day, f"c{c}", 100 + item, 0.01 + 0.001 * item))
    data = pd.DataFrame(rows, columns=["t_dat", "customer_id", "article_id", "price"])
    split = pd.Timestamp("2020-09-09")
    return data[data["t_dat"] < split], data[data["t_dat"] >= split], articles, customers


@pytest.fixture(scope="module")
def ranker(shop):
    train, _, articles, customers = shop
    return CandidateRanker(GENERATORS, n_candidates=20, params=SMALL).fit(train, articles, customers)


def test_every_customer_gets_k_distinct_items(ranker):
    lists = ranker.recommend_all(["c1", "c2", "never-seen"], k=12)
    assert list(lists) == ["c1", "c2", "never-seen"]
    assert all(len(items) == 12 and len(set(items)) == 12 for items in lists.values())
    assert ranker.recommend("c1") == lists["c1"]


def test_label_weeks_never_overlap_their_history(ranker, shop):
    train = shop[0]
    assert len(ranker.label_periods_) == 2
    for history_end, first, last in ranker.label_periods_:
        assert history_end < first and (last - first).days == 6
    assert ranker.label_periods_[-1][2] == train["t_dat"].max()


def test_features_ignore_later_purchases(shop):
    train, _, articles, customers = shop
    cut = pd.Timestamp("2020-09-02")
    history = train[train["t_dat"] < cut]
    seen = []

    class Spy(CandidateRanker):
        def _snapshot(self, history, articles, customers):
            snapshot = super()._snapshot(history, articles, customers)
            seen.append(snapshot)
            return snapshot

    changed = train.copy()
    later = changed["t_dat"] >= cut
    changed.loc[later, "article_id"] = changed.loc[later, "article_id"].to_numpy()[::-1]
    changed.loc[later, "price"] = 9.0
    Spy(GENERATORS, 20, label_weeks=1, params=SMALL).fit(changed, articles, customers)

    ids = ["c1", "c2", "c3"]
    expected = _Snapshot(history, articles, customers, GENERATORS, 20).features(ids)
    pd.testing.assert_frame_equal(seen[0].features(ids), expected)


def test_labels_are_the_products_bought_in_the_label_week(shop):
    train, _, articles, customers = shop
    model = CandidateRanker(GENERATORS, n_candidates=20)
    snapshot = _Snapshot(train, articles, customers, GENERATORS, 20)
    item = snapshot.candidates(["c1"])["article_id"].iloc[3]
    bought = pd.DataFrame({"customer_id": ["c1", "c1", "c2"], "article_id": [item, item, -1]})
    rows = pd.concat(model._training_rows(snapshot, bought))
    assert rows.loc[rows["label"] == 1, "article_id"].tolist() == [item]
    assert set(rows["customer_id"]) == {"c1"}          # c2 bought nothing we suggested


def test_label_customers_can_be_capped(shop):
    train, _, articles, customers = shop
    snapshot = _Snapshot(train, articles, customers, GENERATORS, 20)
    model = CandidateRanker(GENERATORS, n_candidates=20, max_label_customers=10, batch_size=4)
    rows = pd.concat(model._training_rows(snapshot, train))
    assert 0 < rows["customer_id"].nunique() <= 10


def test_ranker_learns_the_pattern(ranker, shop):
    train, test, articles, customers = shop
    trending = PopularityRecommender(weeks=2).fit(train)
    assert evaluate(ranker, test).loc["all", "MAP@12"] > evaluate(trending, test).loc["all", "MAP@12"]


def test_same_data_gives_the_same_lists(ranker, shop):
    train, _, articles, customers = shop
    again = CandidateRanker(GENERATORS, n_candidates=20, params=SMALL).fit(train, articles, customers)
    assert again.recommend_all(["c1", "c5"]) == ranker.recommend_all(["c1", "c5"])


def test_needs_articles_customers_and_history(shop):
    train, _, articles, customers = shop
    with pytest.raises(ValueError):
        CandidateRanker(GENERATORS).fit(train)
    with pytest.raises(ValueError):
        CandidateRanker(GENERATORS, label_weeks=20).fit(train, articles, customers)


def test_route_sends_only_new_customers_to_trends(shop):
    train, _, articles, customers = shop
    routed = routed_ranker(CandidateRanker(GENERATORS, n_candidates=20, params=SMALL))
    routed.fit(train, articles, customers)
    trends = NewCustomerRecommender(weeks=TREND_WEEKS).fit(train, articles, customers)
    lists = routed.recommend_all(["c1", "never-seen"])
    assert lists["never-seen"] == trends.recommend("never-seen")
    assert lists["c1"] == routed.regular_model.recommend("c1")
