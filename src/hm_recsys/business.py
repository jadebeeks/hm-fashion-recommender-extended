"""Translate offline results into business value for the CEO.

Owner: Member 5 (Hybrid, Business Value & Presentation Lead), branch ``m5-hybrid-business``.

Both functions describe purchases that *matched* a recommendation in the test week.
A match does not prove that the recommendation caused the purchase.
"""
from __future__ import annotations

import pandas as pd


def purchases_per_1000_recs(results: pd.DataFrame, k: int = 12) -> pd.DataFrame:
    """Turn hit rates into "purchases caught per 1,000 recommendations" per model.

    ``results`` has one row per model and a ``HitRate@k`` column, as returned by ``evaluate()``.
    Each customer is shown ``k`` products, so 1,000 recommendations reach ``1000 / k`` customers.
    A customer with several matches counts once, so this is a minimum, not the exact number.
    """
    column = f"HitRate@{k}"
    if column not in results.columns:
        raise ValueError(f"Results must contain a '{column}' column.")

    hit_rate = results[column]
    if hit_rate.isna().any() or not hit_rate.between(0, 1).all():
        raise ValueError("Hit rates must be between 0 and 1.")

    return pd.DataFrame({
        "customers with a match per 1,000 customers": hit_rate * 1000,
        "purchases caught per 1,000 recommendations (minimum)": hit_rate * 1000 / k,
    })


def revenue_scenarios(results: pd.DataFrame, assumptions: dict) -> pd.DataFrame:
    """Scenario table of extra revenue vs random and vs 'trending now'.

    ``results`` has one row per model and a ``% of week sales value`` column: the share of
    the week's sales value that was in the model's lists (notebook 05, section 8.1).

    ``assumptions`` must contain:
    - ``model``: the row to evaluate;
    - ``baselines``: the rows to compare it with;
    - ``incremental_shares``: the shares (0 to 1) of matched purchases assumed to be truly extra.
    It may contain ``annual_sales``, to add the uplift in money. Dataset prices appear scaled,
    so this figure has to come from outside the dataset.
    """
    missing = {"model", "baselines", "incremental_shares"} - set(assumptions)
    if missing:
        raise ValueError(f"Missing assumptions: {sorted(missing)}")

    model, baselines = assumptions["model"], assumptions["baselines"]
    unknown = [name for name in [model, *baselines] if name not in results.index]
    if unknown:
        raise ValueError(f"Models not found in results: {unknown}")

    if any(not 0 <= share <= 1 for share in assumptions["incremental_shares"]):
        raise ValueError("Incremental shares must be between 0 and 1.")

    matched = results["% of week sales value"]
    rows = []
    for share in assumptions["incremental_shares"]:
        for baseline in baselines:
            uplift = share * (matched[model] - matched[baseline])
            row = {"incremental share": share, "baseline": baseline, "sales uplift (%)": uplift}
            if "annual_sales" in assumptions:
                row["extra sales"] = assumptions["annual_sales"] * uplift / 100
            rows.append(row)

    return pd.DataFrame(rows)
