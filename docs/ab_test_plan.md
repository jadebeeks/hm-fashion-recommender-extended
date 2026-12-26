# A/B test plan

Owner: Member 5, with Member 1 on the evaluation design. Offline results are an estimate; this plan explains how the company would confirm them live. The test has not been run. The numbers come from section 10.1 of [HM_Recommender_System.ipynb](../HM_Recommender_System.ipynb).

- **Hypothesis:** customers shown our recommendations are more likely to buy than customers shown random products or "trending now".
- **Unit of randomisation:** customer (not session), so a customer always sees the same version.
- **Groups:** A = random (today), B = trending now, C = our hybrid.
- **Primary metric:** share of customers who buy within 14 days.
- **Secondary metrics:** net sales per customer, purchases from recommended items.
- **Guardrail metrics:** return rate, page load time, catalogue coverage, share of sales from new items, buying rate by customer group and age band.
- **Duration:** 14 days, to cover two weekday/weekend cycles.

## Sample size

In the last 14 days of the data, 18.02% of the 483,961 eligible customers bought something. We use a two-sided two-proportion test with 80% power. Alpha is 0.05, split across two comparisons (C vs A and C vs B), so 0.025 each.

| Relative lift to detect | Buying rate after | Customers per group | Total, 3 groups | Share of eligible |
|---|---|---|---|---|
| 2% | 18.38% | 217,864 | 653,592 | 135% (not possible) |
| **3% (chosen)** | **18.56%** | **97,200** | **291,600** | **60%** |
| 5.9% | 19.09% | 25,408 | 76,224 | 16% |

At this size the test can only detect a change in sales per customer of about 5% or more, because spending varies so much. That is why buying rate is the primary metric.

## Decision rule

| Result on buying rate | Decision |
|---|---|
| C beats A and B, and no guardrail worsens | Roll out C to 90% of customers; keep 10% on trending as a long-term comparison |
| C beats A but not B | Roll out trending now, which is simpler |
| C does not beat A | Do not roll out |
| A guardrail worsens | Stop and investigate before any rollout |

## Exploration

New items have no sales, so a hybrid built on past purchases rarely shows them. Thompson sampling could reserve some exposure for them. In our offline replay it made 364 matches, against 130 for random and 472 for always showing the best seller, while giving new items 21.8% of the slots. We would test it as a separate experiment.

## Known gap

"Buy again" was the strongest simple baseline offline (MAP@12 0.0232, against 0.0278 for the hybrid), but it is not a group in this test. A fourth group would show whether the hybrid is worth its extra complexity. It would also need more customers.
