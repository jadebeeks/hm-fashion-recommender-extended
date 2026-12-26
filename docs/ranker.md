# Learned ranking model

This is an extension that Jade Beeks added after the group project. The candidate models were built by the team: buy again and trending (Member 2), item-to-item (Member 3) and content (Member 4). The code is in `src/hm_recsys/ranker.py`.

## Results

**Test week** (2020-09-16 to 2020-09-22, 68,984 customers who bought that week), from `scripts/run_ranker.py`:

| MAP@12 | All | New | Light | Regular |
|---|---|---|---|---|
| Buy again | 0.0232 | 0.0092 | 0.0346 | 0.0261 |
| Team hybrid | 0.0278 | **0.0092** | 0.0388 | 0.0335 |
| Learned ranker | **0.0317** | 0.0082 | **0.0424** | **0.0405** |

The ranker scored 14% higher than the team hybrid overall, but 11% lower for new customers. They have no purchase history, so most of its features are empty for them.

**The fix: route new customers to the team's age-band trends** (`routed_ranker`). The test week had already been used, so this was checked on four earlier weeks instead, with 20,000 customers in each, using `scripts/backtest.py`:

| MAP@12, week starting | Team hybrid | Learned ranker | Routed ranker |
|---|---|---|---|
| 2020-08-19 | 0.0232 | 0.0246 | **0.0250** |
| 2020-08-26 | 0.0211 | 0.0234 | **0.0235** |
| 2020-09-02 | 0.0263 | 0.0302 | **0.0304** |
| 2020-09-09 | 0.0268 | 0.0300 | **0.0301** |
| **Average** | 0.0243 | 0.0270 | **0.0273** |

- The routed ranker beat the team hybrid in all four weeks, by 12% on average (95% bootstrap interval for the MAP@12 gain: 0.0025 to 0.0033).
- The route itself adds little: about 1% over the ranker alone (interval 0.00003 to 0.00047). Its main benefit is that new customers no longer get worse lists than before.
- The routed ranker has **not** been scored on the test week.

## What it trades away

Averages over the same four earlier weeks:

| | Team hybrid | Routed ranker |
|---|---|---|
| Catalogue coverage (share of sold products shown to anyone) | 42.8% | 25.5% |
| Gini (higher = attention on fewer products) | 0.81 | 0.88 |
| Diversity (product groups per list, divided by 12) | 0.26 | 0.26 |

The ranker is more accurate, but it shows a narrower part of the catalogue. Each customer's list stays about as varied as before. A retailer that wants to sell more of its range should weigh this against the accuracy gain and watch coverage in the A/B test.

**What limits it:** the candidate lists contain only 14% of the products a customer goes on to buy, on average. Better ordering cannot recover the other 86%.

## What didn't help: more candidate sources

Two extra sources were tried to raise that 14%: other colours of products the customer had already bought, and recent best sellers in their favourite departments. The rule was set before seeing any results: choose the best option on three weeks (starting 2020-08-19 to 2020-09-02), adopt it only if the 95% interval of its gain is above zero, and use the week of 2020-09-09 as a last check.

| Average of the three weeks | MAP@12 | 95% interval of the gain | Candidate recall | Coverage | Discovery rate |
|---|---|---|---|---|---|
| Current routed ranker | 0.02631 | | 14.0% | 26.5% | 7.3% |
| + other colours | 0.02639 | -0.00023 to +0.00039 | 14.3% | 26.5% | 7.4% |
| + department trends | 0.02623 | -0.00038 to +0.00021 | 15.0% | 26.1% | 7.5% |
| + both | 0.02626 | -0.00037 to +0.00027 | 15.4% | 26.4% | 7.5% |

Discovery rate is the share of returning customers with a match on an article they had never bought.

**None was adopted.** The sources found slightly more of the right products, but the ranker did not turn that into a clear gain. In the check week, other colours scored 2.2% higher (0.0308 against 0.0301, interval 0.0001 to 0.0013). That is encouraging, but it is one week, and it did not meet the rule. The experiment code is not in this repository.

## The idea

The team's hybrid blends two ranked lists with fixed 50/50 weights. The ranker learns from past weeks how much to trust each list, and combines that with facts about the customer and the product.

1. **Candidates.** Four existing models each suggest 50 products per customer: content + trends, buy again, trending by age band, and item-to-item.
2. **Ranking.** A LightGBM model scores each suggested product for that customer. The top 12 are shown.

## What it learns from

| Feature group | Examples |
|---|---|
| Suggestions | Position in each model's list, how many models suggested it |
| Customer and product | Times bought, days since bought, times bought in another colour |
| Product | Buyers in the last 7 and 14 days, whether sales are rising, price, days on sale |
| Customer | Age, number of purchases, days since the last one, usual price |

## How leakage is avoided

- The last training weeks are "label weeks". For each one, the models and features are rebuilt using only earlier purchases, and the label is what the customer bought that week.
- Settings are chosen on the last training week. `run_ranker.py` scores the test week once, at the end. `backtest.py` never loads it.
- `tests/test_ranker.py` changes the later purchases and checks that the features stay the same.

## Limits

- It can only reorder products that a candidate model suggested. Products with no sales yet are still missed.
- It learns from purchases, not from what customers saw, so it cannot show that a recommendation caused a sale.
- The route was suggested by the test-week and validation results. The week of 2020-09-09 was also used to choose the ranker's settings, so the three earlier weeks are the cleaner evidence.
- The bootstrap treats customers as independent and covers only four late-summer weeks, so it says nothing about other seasons.
- Scores only cover customers who bought something in the week being scored.
- It is slower and harder to explain than the hybrid. It is only worth using if it clearly beats the hybrid on the test week.

## Run it

```bash
pip install -r requirements.txt
bash scripts/download_data.sh
python scripts/prepare_data.py
python scripts/run_ranker.py    # test-week comparison, about 10 minutes on a laptop
python scripts/backtest.py      # four earlier weeks, about 5 minutes
```

## Design questions

- **Why two stages?** Scoring every product for every customer is too slow. Simple models narrow about 40,000 products to at most 200, then a stronger model orders them.
- **Why LambdaRank?** The metric depends on order near the top of the list. LambdaRank trains on pairs within one customer's list and weights mistakes near the top more heavily.
- **Why drop customers with no bought candidate from training?** With no positive example there is no order to learn. They stay in the evaluation.
- **Why not use the ranker for everyone?** It did worse for customers with no history. Simple age-band trends were better for them.
