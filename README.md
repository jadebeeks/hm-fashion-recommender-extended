# Right Customer, Right Item: H&M fashion recommender

Group project for **Recommendation Engines** (Bachelor in Data and Business Analytics, IE University, 2026–27).

**Scenario:** We are the data science team at a fashion retailer that currently shows products in random order. We design, build and evaluate a recommender that does better, and present its business value to a non-technical CEO.

**Research question:** Compared with random display and a "trending now" baseline, how much more of next week's purchasing can a hybrid recommender capture across new, light and regular customers? What does it trade off in diversity and catalogue coverage?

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
| Added afterwards | `ranker.py`, `run_ranker.py`, `backtest.py`, `docs/ranker.md`, their tests and result files |
| Completed afterwards | `business.py` and its tests, and the A/B test, architecture and ethics notes in `docs/` |

## Team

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
                     ┌─ new customer (0 purchases)   → trends for their age band      (Member 2)
recommend(customer) ─┼─ light customer (1–4)          → content-based + trends         (Members 4 + 2)
                     └─ regular customer (5+)         → collaborative filtering/hybrid (Members 3 + 5)
new products (no sales yet)                           → content similarity             (Member 4)
```

All models share one interface (`src/hm_recsys/base.py`) and one scoring function (`src/hm_recsys/evaluation.py`).

## Repository layout

```
├── data/
│   ├── raw/                  Kaggle CSVs go here (not in git)
│   └── processed/            shared train/test split (not in git)
├── docs/                     data dictionary, A/B test plan, architecture, ethics
├── notebooks/
│   ├── 00_main_pipeline.ipynb               end-to-end run (Members 1 + 5)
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
│   └── backtest.py           extension: repeats the comparison on four earlier weeks
├── src/hm_recsys/            reusable code, one module per role
└── tests/                    automated data and evaluation tests
```

## Getting started

1. Read **[data/README.md](data/README.md)**. You need a Kaggle account and must accept the competition rules.
2. Follow the setup in **[CONTRIBUTING.md](CONTRIBUTING.md)**.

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
