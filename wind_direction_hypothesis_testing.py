
import pandas as pd
from scipy.stats import kruskal
from itertools import combinations
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

# Load quality-controlled daily dataset
df = pd.read_csv(
    "outputs/quality_controlled_daily_data.csv"
)

print("\nWIND DIRECTION HYPOTHESIS TESTING")
print("=" * 65)

# Check available wind directions
print("\nWIND DIRECTION COUNTS")

print(df["Wind_Direction"].value_counts())

# Descriptive statistics
print("\nDESCRIPTIVE STATISTICS")

summary = df.groupby("Wind_Direction")["PM25"].agg(
    ["count", "mean", "std", "median"]
)

print(summary.round(3))

# Prepare groups
groups = {
    direction: group["PM25"].values
    for direction, group in df.groupby("Wind_Direction")
}

# Kruskal-Wallis test
statistic, p_value = kruskal(*groups.values())

print("\nKRUSKAL-WALLIS TEST")
print("-" * 65)

print("H-statistic:", round(statistic, 4))
print("p-value:", p_value)

alpha = 0.05

if p_value < alpha:
    print("Decision: Reject H0")
    print("Conclusion: PM2.5 distributions differ across at least one wind direction.")
else:
    print("Decision: Fail to reject H0")
    print("Conclusion: Insufficient evidence of differences across wind directions.")

# Pairwise tests
print("\nPAIRWISE MANN-WHITNEY TESTS")
print("-" * 65)

directions = list(groups.keys())

comparisons = []
raw_p_values = []

for direction1, direction2 in combinations(directions, 2):

    stat, p = mannwhitneyu(
        groups[direction1],
        groups[direction2],
        alternative="two-sided"
    )

    comparisons.append(
        (direction1, direction2, stat)
    )

    raw_p_values.append(p)

# Holm correction
if raw_p_values:

    adjusted = multipletests(
        raw_p_values,
        method="holm"
    )[1]

    for comparison, adjusted_p in zip(
        comparisons, adjusted
    ):

        direction1, direction2, stat = comparison

        print(
            direction1,
            "vs",
            direction2,
            "| U:",
            round(stat, 3),
            "| Adjusted p:",
            adjusted_p,
            "| Significant:",
            adjusted_p < alpha
        )

# Save results
summary.to_csv(
    "outputs/wind_direction_summary.csv"
)

print("\nAnalysis completed successfully.")
