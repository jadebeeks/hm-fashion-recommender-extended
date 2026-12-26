"""Checks for the business value functions. Expected values come from notebook 05, section 8."""
import pandas as pd
import pytest

from hm_recsys.business import purchases_per_1000_recs, revenue_scenarios

VALUE = pd.DataFrame(
    {"% of week sales value": [0.0074, 2.1921, 4.7570]},
    index=["Random (today)", "Trending now", "Switching + mixed hybrid"],
)
ASSUMPTIONS = {
    "model": "Switching + mixed hybrid",
    "baselines": ["Random (today)", "Trending now"],
    "incremental_shares": [0.10, 0.25, 0.50],
}


def test_purchases_per_1000_recs():
    results = pd.DataFrame({"HitRate@12": [0.12, 0.0]}, index=["a", "b"])
    table = purchases_per_1000_recs(results)

    assert table.loc["a"].tolist() == pytest.approx([120, 10])
    assert table.loc["b"].tolist() == [0, 0]


@pytest.mark.parametrize("frame", [
    pd.DataFrame({"MAP@12": [0.1]}),
    pd.DataFrame({"HitRate@12": [1.5]}),
    pd.DataFrame({"HitRate@12": [float("nan")]}),
])
def test_purchases_per_1000_recs_rejects_bad_input(frame):
    with pytest.raises(ValueError):
        purchases_per_1000_recs(frame)


def test_revenue_scenarios_match_the_notebook():
    table = revenue_scenarios(VALUE, ASSUMPTIONS)
    uplift = table.pivot(index="incremental share", columns="baseline", values="sales uplift (%)")

    assert uplift["Random (today)"].tolist() == pytest.approx([0.4750, 1.1874, 2.3748], abs=1e-4)
    assert uplift["Trending now"].tolist() == pytest.approx([0.2565, 0.6412, 1.2824], abs=1e-4)
    assert "extra sales" not in table


def test_revenue_scenarios_in_money():
    table = revenue_scenarios(VALUE, {**ASSUMPTIONS, "annual_sales": 1_000})
    assert table["extra sales"].tolist() == pytest.approx((table["sales uplift (%)"] * 10).tolist())


@pytest.mark.parametrize("change", [
    {"model": "not a model"},
    {"baselines": ["not a model"]},
    {"incremental_shares": [25]},
])
def test_revenue_scenarios_rejects_bad_assumptions(change):
    with pytest.raises(ValueError):
        revenue_scenarios(VALUE, {**ASSUMPTIONS, **change})


def test_revenue_scenarios_requires_every_assumption():
    with pytest.raises(ValueError):
        revenue_scenarios(VALUE, {"model": "Trending now"})
