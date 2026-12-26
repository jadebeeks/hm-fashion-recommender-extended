# Ethics and bias

Owner: Member 5 (with input from all, especially Members 2 and 4). The numbers come from section 10.5 of [HM_Recommender_System.ipynb](../HM_Recommender_System.ipynb).

- **Popularity bias:** showing only best sellers makes them sell even more. The hybrid shows 23.04% of the catalogue against 0.01% for trending, but its Gini of 0.85 means attention is still concentrated on few products.
- **Fairness across age bands:** the hybrid beats trending in every age band, but quality is uneven. Its hit rate runs from 9.91% (ages 0-24) to 14.06% (65+), so results by age are a guardrail in the A/B test.
- **Filter bubbles:** content-based lists can repeat the same product in several colours. Blending with buy again raises diversity from 0.16 to 0.26. Customers should still be able to browse the full catalogue.
- **Privacy:** the system uses anonymised IDs, purchase history, product information and age. Age only chooses trends for customers without purchases. In production, H&M would need a lawful basis, clear information and an opt-out.
- **Sustainability:** a system that raises sales can also encourage overconsumption and returns, so the A/B test tracks returns as well as sales.
- **Limits of the evidence:** the data only shows purchases made under the display customers actually saw. A match does not prove that the recommendation caused the purchase.
