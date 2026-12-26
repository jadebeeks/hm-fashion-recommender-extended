"""Build the data behind ``docs/demo/index.html`` from a made-up shop.

The Kaggle data may not be shared, so the demo invents products, customers and purchases, then
runs the project's real models on them. The scores in the README come from the real data, not
from here. Customers are picked by a fixed rule (the first few in each group), not by result.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hm_recsys.baselines import BuyAgainRecommender, NewCustomerRecommender, PopularityRecommender, age_band
from hm_recsys.data import assign_segments
from hm_recsys.hybrid import SwitchingHybrid, WeightedHybrid
from hm_recsys.ranker import TREND_WEEKS, CandidateRanker, default_generators, routed_ranker

OUT = Path(__file__).resolve().parents[1] / "docs" / "demo" / "data.js"
SEED, N_CUSTOMERS, DAYS = 7, 3_000, 91
SHOWN = {"regular": 3, "light": 3, "new": 2}
COLOURS = ["Black", "White", "Navy", "Beige", "Red", "Green"]
TYPES = {  # type: (typical price in euros, description, product names)
    "T-shirt": (12, "soft cotton jersey top with short sleeves", ["Alba", "Bruno", "Cleo"]),
    "Shirt": (30, "woven shirt with collar and buttons", ["Dario", "Elsa", "Fido"]),
    "Sweater": (35, "fine knit wool jumper with long sleeves", ["Greta", "Hugo", "Iris"]),
    "Jacket": (60, "lined outerwear with zip and pockets", ["Jonas", "Kira", "Luca"]),
    "Dress": (40, "flowing dress with a gathered waist", ["Mila", "Nora", "Olive"]),
    "Skirt": (25, "pleated skirt with an elastic waist", ["Petra", "Quinn", "Rosa"]),
    "Trousers": (38, "tailored trousers with pressed creases", ["Stella", "Tomas", "Una"]),
    "Shorts": (20, "relaxed summer shorts with a drawstring", ["Vera", "Willow", "Xavi"]),
}


def make_shop():
    rows = []
    for t, (kind, (price, text, names)) in enumerate(TYPES.items()):
        for n, name in enumerate(names):
            for colour in COLOURS:
                rows.append((1000 + len(rows), t * 10 + n, name, kind, "Clothes", colour, text, price + 3 * n))
    return pd.DataFrame(rows, columns=["article_id", "product_code", "prod_name", "product_type_name",
                                       "product_group_name", "colour_group_name", "detail_desc", "price"])


def make_purchases(articles, rng):
    """Shoppers mix re-buying, their own taste, and whatever is popular that week."""
    n_items = len(articles)
    kinds = pd.factorize(articles["product_type_name"])[0]
    colours = pd.factorize(articles["colour_group_name"])[0]
    popularity = rng.exponential(1.0, n_items)
    drift = rng.normal(0, 0.12, n_items)
    ages = rng.integers(18, 72, N_CUSTOMERS)
    rows = []
    for c in range(N_CUSTOMERS):
        taste = np.where(np.isin(kinds, rng.choice(len(TYPES), 2, replace=False)), 6.0, 0.4)
        taste = taste * np.where(np.isin(colours, rng.choice(len(COLOURS), 2, replace=False)), 3.0, 1.0)
        first_day = rng.integers(0, 85) if rng.random() < 0.7 else rng.integers(84, DAYS)
        visits = np.sort(rng.integers(first_day, DAYS, 1 + rng.poisson(3)))
        own = []
        for day in visits:
            for _ in range(1 + rng.poisson(0.5)):
                if own and rng.random() < 0.3:
                    item = own[-1 - min(int(rng.exponential(1.5)), len(own) - 1)]
                else:
                    weight = taste * popularity * np.exp(drift * day / 7)
                    item = rng.choice(n_items, p=weight / weight.sum())
                own.append(item)
                rows.append((day, f"c{c:04d}", item))
    data = pd.DataFrame(rows, columns=["day", "customer_id", "item"])
    data["t_dat"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(data["day"], unit="D")
    data["article_id"] = articles["article_id"].to_numpy()[data["item"]]
    data["price"] = articles["price"].to_numpy()[data["item"]].astype(float)
    customers = pd.DataFrame({"customer_id": [f"c{c:04d}" for c in range(N_CUSTOMERS)], "age": ages})
    return data.sort_values("t_dat", kind="stable", ignore_index=True), customers


REASONS = {  # reason: (features whose contributions count towards it, when it can be said)
    "again": (["times_bought", "days_since_bought", "rank_buy_again"], lambda r: r["times_bought"] > 0),
    "colour": (["times_bought_product"], lambda r: r["times_bought"] == 0 and r["times_bought_product"] > 0),
    "similar": (["rank_content"], lambda r: r["rank_content"] <= 12),
    "others": (["rank_item_item"], lambda r: r["rank_item_item"] <= 12),
    "popular": (["item_buyers_7d", "item_buyers_14d", "item_trend", "rank_trending"], lambda r: True),
}


def explain(ranker, customer_id, items):
    """The reason that adds most to each product's score, using LightGBM's own contributions."""
    df = ranker.snapshot_.features([customer_id]).set_index("article_id")
    X = df[ranker.features_].astype("float32")
    parts = pd.DataFrame(ranker.model_.booster_.predict(X, pred_contrib=True)[:, :-1],
                         index=df.index, columns=ranker.features_)
    text = {}
    for item in items:
        row = df.loc[item]
        allowed = {key: parts.loc[item, cols].sum() for key, (cols, valid) in REASONS.items() if valid(row)}
        best = max(allowed, key=allowed.get)
        n = int(row["times_bought"])
        text[item] = {
            "again": f"Bought {n} times before" if n > 1 else "Bought once before",
            "colour": "Bought in another colour", "similar": "Similar to past purchases",
            "others": "Bought by similar shoppers", "popular": "Selling well now"}[best]
    return text


def main():
    rng = np.random.default_rng(SEED)
    articles = make_shop()
    data, customers = make_purchases(articles, rng)
    train, test = data[data["day"] < 84], data[data["day"] >= 84]

    new = NewCustomerRecommender(weeks=TREND_WEEKS)
    buy_again = BuyAgainRecommender(fallback=NewCustomerRecommender(weeks=TREND_WEEKS))
    mixed = WeightedHybrid([default_generators()["content"](), buy_again], [0.5, 0.5])
    models = {
        "trending": PopularityRecommender(weeks=TREND_WEEKS),
        "hybrid": SwitchingHybrid(new, mixed, mixed),
        "ranker": routed_ranker(CandidateRanker(params={"n_estimators": 100, "min_child_samples": 20})),
    }
    for model in models.values():
        model.fit(train, articles, customers)
    models["again"] = buy_again

    buyers = pd.Series(sorted(test["customer_id"].unique()))
    segments = assign_segments(train, buyers).astype(str)
    bands = age_band(customers.set_index("customer_id")["age"])
    people = []
    for segment, count in SHOWN.items():
        for customer_id in buyers[segments == segment].head(count):
            history = train[train["customer_id"] == customer_id].sort_values("t_dat", ascending=False)
            lists = {name: [int(i) for i in m.recommend(customer_id, 12)] for name, m in models.items()}
            if segment == "new":
                why = {i: f"Popular with ages {bands[customer_id]}" for i in lists["ranker"]}
            else:
                why = explain(models["ranker"].regular_model, customer_id, lists["ranker"])
            people.append({
                "segment": segment, "age": int(customers.set_index("customer_id")["age"][customer_id]),
                "purchases": len(history),
                "history": [{"id": int(r.article_id), "days": 84 - int(r.day)} for r in history.head(8).itertuples()],
                "bought": sorted(int(i) for i in test.loc[test["customer_id"] == customer_id, "article_id"].unique()),
                "lists": lists, "why": why})

    products = {int(r.article_id): [r.prod_name, r.product_type_name, r.colour_group_name, r.price]
                for r in articles.itertuples()}
    OUT.write_text("// Made-up data, written by scripts/build_demo.py\nconst DEMO = "
                   + json.dumps({"products": products, "people": people}, separators=(",", ":")) + ";\n")
    for p in people:
        hits = {name: len(set(items) & set(p["bought"])) for name, items in p["lists"].items()}
        print(p["segment"], p["purchases"], "bought", len(p["bought"]), hits, sorted(set(p["why"].values())))


if __name__ == "__main__":
    main()
