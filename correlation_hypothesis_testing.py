
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load quality-controlled data
df = pd.read_csv(
    "outputs/quality_controlled_daily_data.csv"
)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Variables to test
variables = [
    "Wind_Speed",
    "Temperature",
    "Dew_Point",
    "Pressure"
]

alpha = 0.05

print("\nSPEARMAN CORRELATION HYPOTHESIS TESTING")
print("=" * 65)

results = []

for variable in variables:

    rho, p_value = spearmanr(
        df["PM25"],
        df[variable]
    )

    results.append({
        "Variable": variable,
        "Spearman_Rho": rho,
        "Raw_P_Value": p_value
    })

# Holm correction for four comparisons
raw_pvalues = [
    result["Raw_P_Value"] for result in results
]

adjusted_pvalues = multipletests(
    raw_pvalues,
    method="holm"
)[1]

for i, result in enumerate(results):

    result["Holm_Adjusted_P_Value"] = adjusted_pvalues[i]

    if adjusted_pvalues[i] < alpha:
        result["Decision"] = "Reject H0"
        result["Conclusion"] = "Significant association"
    else:
        result["Decision"] = "Fail to reject H0"
        result["Conclusion"] = "Not significant"

    print("\nVariable:", result["Variable"])
    print("Spearman rho:", round(result["Spearman_Rho"], 4))
    print("Raw p-value:", result["Raw_P_Value"])
    print(
        "Holm adjusted p-value:",
        result["Holm_Adjusted_P_Value"]
    )
    print("Decision:", result["Decision"])
    print("Conclusion:", result["Conclusion"])

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "outputs/spearman_hypothesis_test_results.csv",
    index=False
)

print("\n" + "=" * 65)
print("CORRELATION HYPOTHESIS TESTING COMPLETED")
print("=" * 65)

print("\nResults summary:")
print(results_df.round(5).to_string(index=False))

print("\nGenerated file:")
print("outputs/spearman_hypothesis_test_results.csv")
