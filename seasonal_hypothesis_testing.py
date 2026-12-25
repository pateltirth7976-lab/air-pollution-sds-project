
import pandas as pd
import numpy as np
from scipy.stats import kruskal, ttest_ind, t
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.multitest import multipletests
import itertools
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load quality-controlled daily dataset
df = pd.read_csv("outputs/quality_controlled_daily_data.csv")

# Set seasonal order
seasons = ["Spring", "Summer", "Autumn", "Winter"]

# Extract PM2.5 values for each season
groups = {
    season: df.loc[df["Season"] == season, "PM25"].dropna().values
    for season in seasons
}

# Display descriptive statistics
print("\nSEASONAL DESCRIPTIVE STATISTICS")
summary = df.groupby("Season")["PM25"].agg(
    ["count", "mean", "std", "median", "min", "max"]
).reindex(seasons)

print(summary.round(3))

summary.to_csv("outputs/seasonal_test_descriptives.csv")

# -------------------------------------------------
# TEST 1: WELCH'S ONE-WAY ANOVA
# -------------------------------------------------

print("\n" + "=" * 55)
print("WELCH'S ONE-WAY ANOVA")
print("=" * 55)

welch_result = anova_oneway(
    list(groups.values()),
    use_var="unequal"
)

welch_stat = welch_result.statistic
welch_p = welch_result.pvalue

print("Welch F-statistic:", round(welch_stat, 4))
print("Numerator degrees of freedom:", round(welch_result.df_num, 3))
print("Denominator degrees of freedom:", round(welch_result.df_denom, 3))
print("P-value:", welch_p)

if welch_p < 0.05:
    print("Decision: Reject the null hypothesis.")
    print("Conclusion: Seasonal mean PM2.5 levels differ significantly.")
else:
    print("Decision: Fail to reject the null hypothesis.")
    print("Conclusion: Insufficient evidence of seasonal mean differences.")

# -------------------------------------------------
# TEST 2: KRUSKAL-WALLIS TEST
# -------------------------------------------------

print("\n" + "=" * 55)
print("KRUSKAL-WALLIS TEST")
print("=" * 55)

kruskal_result = kruskal(*groups.values())

h_stat = kruskal_result.statistic
k_p = kruskal_result.pvalue

print("H-statistic:", round(h_stat, 4))
print("P-value:", k_p)

# Epsilon-squared effect size
n = sum(len(values) for values in groups.values())
k = len(groups)

epsilon_squared = max(0, (h_stat - k + 1) / (n - k))

print("Epsilon-squared effect size:", round(epsilon_squared, 4))

if k_p < 0.05:
    print("Decision: Reject the null hypothesis.")
    print("Conclusion: Seasonal PM2.5 distributions differ significantly.")
else:
    print("Decision: Fail to reject the null hypothesis.")
    print("Conclusion: Insufficient evidence of seasonal distribution differences.")

# -------------------------------------------------
# TEST 3: PAIRWISE WELCH T-TESTS
# -------------------------------------------------

print("\n" + "=" * 55)
print("PAIRWISE WELCH T-TESTS WITH HOLM CORRECTION")
print("=" * 55)

pairwise_results = []

for season1, season2 in itertools.combinations(seasons, 2):

    result = ttest_ind(
        groups[season1],
        groups[season2],
        equal_var=False
    )

    pairwise_results.append({
        "Season_1": season1,
        "Season_2": season2,
        "T_Statistic": result.statistic,
        "Raw_P_Value": result.pvalue
    })

# Correct for multiple comparisons
raw_pvalues = [
    item["Raw_P_Value"] for item in pairwise_results
]

adjusted = multipletests(
    raw_pvalues,
    method="holm"
)[1]

for i, item in enumerate(pairwise_results):
    item["Holm_Adjusted_P_Value"] = adjusted[i]
    item["Significant"] = adjusted[i] < 0.05

    print(
        item["Season_1"], "vs", item["Season_2"],
        "| t =", round(item["T_Statistic"], 4),
        "| Adjusted p =", round(adjusted[i], 6),
        "| Significant =", item["Significant"]
    )

pairwise_df = pd.DataFrame(pairwise_results)

pairwise_df.to_csv(
    "outputs/seasonal_pairwise_tests.csv",
    index=False
)

# -------------------------------------------------
# SAVE MAIN TEST RESULTS
# -------------------------------------------------

results = pd.DataFrame([
    {
        "Test": "Welch One-Way ANOVA",
        "Statistic": welch_stat,
        "P_Value": welch_p,
        "Alpha": 0.05
    },
    {
        "Test": "Kruskal-Wallis",
        "Statistic": h_stat,
        "P_Value": k_p,
        "Alpha": 0.05
    }
])

results.to_csv(
    "outputs/seasonal_hypothesis_test_results.csv",
    index=False
)

print("\n" + "=" * 55)
print("SEASONAL HYPOTHESIS TESTING COMPLETED")
print("=" * 55)

print("\nGenerated files:")
print("1. outputs/seasonal_test_descriptives.csv")
print("2. outputs/seasonal_pairwise_tests.csv")
print("3. outputs/seasonal_hypothesis_test_results.csv")
