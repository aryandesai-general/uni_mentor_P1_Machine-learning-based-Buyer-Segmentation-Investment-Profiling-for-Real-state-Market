# What distinguishes buyers in this real estate portfolio?

**Aryan Desai · Data Science Intern · Unified Mentor, in collaboration with Parcl Co. Limited · October 2026**

## Study question

Do clients who buy similar properties form distinct groups? The four-group model gives a clear but narrow answer. It separates buyers by their recorded country of residence. Buyers in all four groups bought roughly three and a half units on average, and their mean spending was similar. A second fit that excluded geography produced substantially different memberships.

## Records and unit of analysis

The supplied files contain 10,000 listings and 2,000 client profiles. Of those listings, 7,305 are marked sold and 2,695 are available. Each sold record links to a known client. All 2,000 clients appear in at least one sale. The model uses one row per buyer so that someone with several purchases still contributes one observation.

For each buyer, the pipeline sums sale prices, counts units, and calculates mean unit price, mean floor area and the fraction of purchased units classified as offices. Unsold listings are excluded from these calculations. Prices are reported in the dollar units shown in the source. A loan application records a request for financing. It does not establish the amount borrowed or whether a loan closed.

## Methods

The pipeline strips currency formatting and normalizes client type and purchase purpose. It interprets hyphenated birth dates as day-month-year following the source script’s convention, and slash-separated dates as month/day/year. Age is approximate, calculated as 2026 minus birth year. Names, exact birth dates and identifiers are excluded from model inputs.

The model uses 33 numeric inputs, including the purchase measures, age, satisfaction, binary flags, referral channel, country and macro-region. Each column is standardized before fitting. Including country, macro-region and international status gives geography several ways to influence distance. Standardizing rare binary indicators can further increase their influence.

K-Means uses 25 initializations and a fixed seed of 42. Ward clustering merges groups using Euclidean distances. Both methods were fitted for 2 through 8 groups. The silhouette coefficient measures cohesion relative to the nearest alternative group. Higher values indicate better separation under this feature representation. The comparison CSV also records Davies–Bouldin scores and K-Means inertia.

| Fit | Four-group silhouette | Highest silhouette tested | Group count at highest score |
| --- | ---: | ---: | ---: |
| K-Means | 0.357 | 0.383 | 7 |
| Ward | 0.344 | 0.390 | 7 |

Four groups retain the project's original reporting scope. Seven groups scored highest for both methods over the tested range. Neither result establishes a universally best number of buyer types. The two PCA axes displayed in the dashboard capture 19.85% of total variance, so the scatterplot shows only part of the separation.

## What the four K-Means groups contain

| Group | Recorded residence | Buyers | Share | Mean total spend | Mean units | Applied for a loan |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | USA | 1,538 | 76.90% | $1,269,852 | 3.68 | 36.7% |
| 2 | Mexico | 40 | 2.00% | $1,210,744 | 3.60 | 40.0% |
| 3 | Canada | 85 | 4.25% | $1,207,423 | 3.53 | 38.8% |
| 4 | Australia and six European countries | 337 | 16.85% | $1,236,373 | 3.58 | 36.5% |

The smallest group illustrates the risk of assigning a persona from a relative difference. Mexico has the highest share of corporate clients among the four groups, yet only 3 of its 40 buyers are recorded as companies. Similarly, the data gives no purchase history outside this portfolio, so a US buyer cannot be identified as a first-time homeowner from these records.

## Sensitivity to geography

Keeping the buyers, algorithm and group count fixed, the analysis refits K-Means after removing country, macro-region and international status. Agreement with the original partition falls to an adjusted Rand index of −0.0045. Zero represents chance-level agreement after accounting for group sizes. The change shows how strongly the findings depend on feature selection. It does not establish a causal effect of residence on purchases.

## Scope and next question

The available records support a geographic portfolio summary and a comparison of observed purchase patterns. They contain no campaign spending, lead outcomes, prior ownership or household wealth. The project therefore cannot quantify acquisition-cost savings, conversion gains or investor wealth. The supplied material also leaves the sampling process and the origin of the records undocumented, which limits generalization to other markets.

A follow-up study could group buyers on purchase measures alone, then describe each group using residence and client type after fitting. Repeating that analysis across time periods would help determine whether the purchase patterns persist as new sales arrive.
