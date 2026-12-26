# Architecture, scalability and monitoring

Owner: Member 5 (with input from all). This is a proposed design: the project is a proof of concept and is not deployed. The numbers come from sections 9 and 10 of [HM_Recommender_System.ipynb](../HM_Recommender_System.ipynb), run on a laptop.

## Batch, not real time

Every night: load new purchases and products, retrain, build 12 products per customer, and save the lists in a store that the website or app reads. Fashion trends move over days, so a nightly refresh is enough, and reading a stored list keeps pages fast.

## Cold-start routing

| Customer | What they receive |
|---|---|
| New or unknown (0 purchases in 12 weeks) | Trending items for their age band, or global trends if age is unknown |
| Light (1 to 4) and regular (5+) | 50/50 rank blend of content + trends and buy again |

The switch is in `SwitchingHybrid` and the blend is in `WeightedHybrid`, both in `src/hm_recsys/hybrid.py`. Collaborative filtering is not in the final system because it scored lower on the validation week.

## Scaling

- Fitting on 3,664,080 purchases took 23 seconds.
- Lists for all 1,371,980 customers took 5.6 minutes.
- To go further: build lists in parallel batches, refresh inactive customers less often, and serve all unknown customers from one shared list.

## Monitoring

| What to watch | Response |
|---|---|
| Hit rate@12 and MAP@12 | Compare with trending, check the data, retrain |
| Coverage and Gini | Review the blend, increase exploration |
| Hit rate by customer group and age band | Review that group's route |
| Job success and data freshness | Alert, then serve the last valid lists |
| Page load time | Roll back if significantly slower |
| Return rate | Stop and investigate if it worsens |

An alert fires when a quality metric is below its test-week value for two weeks in a row.

## Fallbacks

If a nightly job fails, keep serving the last valid lists. A customer without a stored list gets the trending list.
