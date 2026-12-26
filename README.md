# Right Customer, Right Item: H&M fashion recommender

Which 12 products should a fashion retailer show each customer next week? This project trains on 3.66 million H&M purchases and tests on 68,984 customers in a later week.

It began as a five-person university project. I (Jade Beeks) later extended it with a model that learns how to order the team's recommendations.

**[Try the interactive demo](https://jadebeeks.github.io/hm-fashion-recommender-extended/demo/)**: pick a made-up shopper and compare what each model would show them.

![Left: on the test week, MAP@12 is 0.0072 for trending now, 0.0232 for buy again, 0.0278 for the team hybrid and 0.0317 for the learned ranker. Right: the extension beats the team hybrid in each of four earlier weeks.](reports/figures/ranker_results.png)

| Test week | Ranking quality (MAP@12) | Customers who bought something from their 12 |
|---|---|---|
| Trending now | 0.0072 | 6.1% |
| Buy again | 0.0232 | 10.4% |
| Team hybrid | 0.0278 | 11.0% |
| **Learned ranker (extension)** | **0.0317** | **12.8%** |

**What the results say**
- **Repeat purchases are the bar to beat.** Simply showing people what they bought before scores more than three times as high as showing best sellers.
- **Learning the order helps.** The ranker beats the team's fixed 50/50 blend by 14% on the test week.
- **It doesn't help everyone.** The ranker did worse for customers with no history, so the final version gives them best sellers for their age group.
- **Accuracy costs variety.** On four earlier weeks, the final version showed 26% of the catalogue, against 43% for the team hybrid. [More on this](docs/ranker.md#what-it-trades-away).
- **This is offline evidence.** It shows better matches with real purchases, not extra sales. The [A/B test plan](docs/ab_test_plan.md) describes how to check that.

MAP@12 rewards putting products the customer went on to buy near the top of their 12.

## Extension after the group project

The recommender was built by a team of five. After the project ended, Jade Beeks added a second stage: a LightGBM model that learns how to order the products the team's models suggest.

| MAP@12 | Team hybrid | Extension | Change |
|---|---|---|---|
| Test week, 68,984 customers | 0.0278 | 0.0317 (learned ranker) | +14% |
| Average of four earlier weeks, 20,000 customers each | 0.0243 | 0.0273 (ranker + new-customer route) | +12% |

The ranker alone did worse for customers with no purchase history, so the final version keeps the team's age-band trends for them. These are offline results: they show better matches with past purchases, not extra sales. Method, results by customer group and limits: **[docs/ranker.md](docs/ranker.md)**.

| | Files |
|---|---|
| Team project | everything not listed below |
| Added afterwards | `ranker.py`, `run_ranker.py`, `backtest.py`, `plot_results.py`, `build_demo.py`, `docs/ranker.md`, `docs/demo/`, their tests, results and chart |
| Completed afterwards | `business.py` and its tests, and the A/B test, architecture and ethics notes in `docs/` |

## The team project

Group project for **Recommendation Engines** (Bachelor in Data and Business Analytics, IE University, 2026-27).

**Scenario:** We are the data science team at a fashion retailer that currently shows products in random order. We design, build and evaluate a recommender that does better, and present its business value to a non-technical CEO.

**Research question:** Compared with random display and a "trending now" baseline, how much more of next week's purchasing can a hybrid recommender capture across new, light and regular customers? What does it trade off in diversity and catalogue coverage?

The full report, with all outputs, is [HM_Recommender_System.ipynb](HM_Recommender_System.ipynb).

### Team

See **[ROLES.md](ROLES.md)** for each member's full responsibilities.

| # | Role | Branch |
|---|------|--------|
| 1 | Data & Evaluation Lead | `m1-data-eval` |
| 2 | Baselines & New Customers | `m2-baselines` |
| 3 | Collaborative Filtering | `m3-collaborative` |
| 4 | Content-Based & New Products | `m4-content` |
| 5 | Hybrid, Business Value & Presentation Lead | `m5-hybrid-business` |

## How the system works

```
                       new customer (0 purchases)  → best sellers for their age band
recommend(customer) ──┤
                       light (1-4) and regular (5+)
                         1. four team models each suggest 50 products:
                            content + trends, buy again, trending, item-to-item
                         2. extension: a LightGBM model orders them, top 12 shown
```

The team's own final system uses the same route for new customers, and a fixed 50/50 blend of content + trends and buy again for everyone else. Products with no sales yet are handled separately, by content similarity (notebook 04).

All models share one interface (`src/hm_recsys/base.py`) and one scoring function (`src/hm_recsys/evaluation.py`).

## Repository layout

```
├── data/
│   ├── raw/                  Kaggle CSVs go here (not in git)
│   └── processed/            shared train/test split (not in git)
├── HM_Recommender_System.ipynb   the team's full report, with outputs
├── docs/                     data dictionary, A/B test plan, architecture, ethics, ranker
├── notebooks/
│   ├── 00_main_pipeline.ipynb               early outline; see the full report instead
│   ├── 01_eda.ipynb                         Member 1
│   ├── 02_baselines.ipynb                   Member 2
│   ├── 03_collaborative_filtering.ipynb     Member 3
│   ├── 04_content_based.ipynb               Member 4
│   └── 05_hybrid_and_business_value.ipynb   Member 5
├── reports/
│   ├── ranker_results.json   test-week scores for the extension
│   ├── backtest_results.json scores on four earlier weeks
│   ├── figures/              charts for the slides
│   └── presentation/         the CEO deck
├── scripts/
│   ├── download_data.sh      downloads the dataset from Kaggle
│   ├── prepare_data.py       creates the training and testing datasets
│   ├── run_ranker.py         extension: compares the ranker with the team's models
│   ├── backtest.py           extension: repeats the comparison on four earlier weeks
│   ├── plot_results.py       extension: draws the chart above from the saved results
│   └── build_demo.py         extension: builds the demo data from a made-up shop
├── src/hm_recsys/            reusable code, one module per role
└── tests/                    automated data and evaluation tests
```

## Getting started

1. Read **[data/README.md](data/README.md)**. You need a Kaggle account and must accept the competition rules.
2. Install, prepare the data and reproduce the results:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash scripts/download_data.sh
python scripts/prepare_data.py
python scripts/run_ranker.py     # about 10 minutes on a laptop
python scripts/backtest.py       # about 5 minutes
```

On a Mac, LightGBM may also need `brew install libomp`. Notebook 05 and the full report also use `recmetrics`, which asks for an older pandas: install it with `pip install --no-deps recmetrics funcsigs plotly`.

## Dataset

[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) on Kaggle: transactions, customers and articles (product metadata).

**The data is not stored in this repository.** Kaggle competition data may not be redistributed, and the transactions file (~3 GB) is too large for GitHub. Each member downloads it with `scripts/download_data.sh`.

## Data preparation

We use the most recent 12 weeks of transactions for training and the following 7 days for testing.

The training period runs from 2020-06-24 to 2020-09-15, containing 3,664,080 transactions. The testing period runs from 2020-09-16 to 2020-09-22, containing 240,311 transactions.

The datasets are split chronologically to avoid training on future transactions.

To prepare the data, run:

```bash
python scripts/prepare_data.py
```

The processed files are saved as `train.parquet` and `test.parquet` inside `data/processed/`.

## Evaluation

All recommendation models use the shared evaluation framework in `src/hm_recsys/evaluation.py`.

The evaluation metrics include:

- MAP@12
- Recall@12
- NDCG@12
- Hit Rate@12
- Catalogue Coverage
- Gini Index
- Intra-list Diversity
- Novelty

Models can also be evaluated separately for new, light and regular customers, as well as by customer age groups when the required data is available.

## Exploratory Data Analysis

The EDA is available in `notebooks/01_eda.ipynb`.

It examines sales trends, weekly seasonality, customer demographics, product popularity, repeat-purchase behaviour and sales channels.

The notebook also covers customer segmentation, new-item cold starts, missing values and chronological data leakage checks.

## Testing

Automated tests cover the data preparation, evaluation, recommenders, business value functions and ranker.

To run the tests:

```bash
python -m pytest -q
```

113 tests pass. One more is skipped unless the optional `spacy` package is installed.

## AI use

Generative AI was used to help plan the project and set up this repository. Each member keeps a short log of their own AI use for the final acknowledgement the syllabus asks for.
