
import pandas as pd
import numpy as np
from scipy.stats import t as t_dist
import statsmodels.api as sm
import os

os.makedirs("outputs", exist_ok=True)

# Load and sort the daily dataset
df = pd.read_csv(
    "outputs/quality_controlled_daily_data.csv"
)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

predictors = [
    "Wind_Speed",
    "Temperature",
    "Dew_Point",
    "Pressure"
]

# Prepare regression data
data = df[["Date", "PM25"] + predictors].dropna().copy()

X = sm.add_constant(data[predictors])
y = data["PM25"].to_numpy()

X_array = X.to_numpy(dtype=float)
dates = data["Date"].dt.normalize()

# Fit OLS
model = sm.OLS(y, X_array).fit()

# Calendar-day index
day_numbers = (
    dates - pd.Timestamp("1970-01-01")
).dt.days.to_numpy()

# Regression scores
residuals = model.resid
scores = X_array * residuals[:, None]

# Matrix inverse
bread = np.linalg.inv(X_array.T @ X_array)

def calendar_hac_covariance(scores, day_numbers, bandwidth):
    """
    Bartlett-kernel HAC covariance using actual
    calendar-day distances, including missing dates.
    """

    n, k = scores.shape

    meat = scores.T @ scores

    date_lookup = {
        int(day): i
        for i, day in enumerate(day_numbers)
    }

    for lag in range(1, bandwidth + 1):

        weight = 1 - lag / (bandwidth + 1)

        for day, i in date_lookup.items():

            j = date_lookup.get(day + lag)

            if j is not None:
                meat += weight * (
                    np.outer(scores[i], scores[j])
                    + np.outer(scores[j], scores[i])
                )

    # Small-sample correction
    correction = n / (n - k)

    covariance = (
        correction * bread @ meat @ bread
    )

    return covariance


print("\nCALENDAR-TIME-AWARE HAC REGRESSION")
print("=" * 70)

print("\nOLS R-squared:", round(model.rsquared, 4))
print("Adjusted R-squared:", round(model.rsquared_adj, 4))
print("Observations:", len(data))

all_results = []

for bandwidth in [7, 14, 30]:

    covariance = calendar_hac_covariance(
        scores,
        day_numbers,
        bandwidth
    )

    standard_errors = np.sqrt(
        np.diag(covariance)
    )

    t_values = model.params / standard_errors

    degrees_freedom = len(data) - len(model.params)

    p_values = 2 * t_dist.sf(
        np.abs(t_values),
        df=degrees_freedom
    )

    critical_value = t_dist.ppf(
        0.975,
        df=degrees_freedom
    )

    lower = model.params - critical_value * standard_errors
    upper = model.params + critical_value * standard_errors

    names = ["Intercept"] + predictors

    print("\n" + "-" * 70)
    print("HAC BANDWIDTH:", bandwidth, "CALENDAR DAYS")
    print("-" * 70)

    for i, name in enumerate(names):

        print("\nVariable:", name)
        print("Coefficient:", round(model.params[i], 5))
        print("HAC standard error:", round(standard_errors[i], 5))
        print("t-statistic:", round(t_values[i], 4))
        print("HAC p-value:", p_values[i])
        print(
            "95% CI:",
            (round(lower[i], 5), round(upper[i], 5))
        )

        all_results.append({
            "Bandwidth_Days": bandwidth,
            "Variable": name,
            "Coefficient": model.params[i],
            "HAC_Standard_Error": standard_errors[i],
            "T_Statistic": t_values[i],
            "HAC_P_Value": p_values[i],
            "CI_Lower": lower[i],
            "CI_Upper": upper[i]
        })

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    "outputs/calendar_hac_regression_results.csv",
    index=False
)

print("\n" + "=" * 70)
print("HAC REGRESSION ANALYSIS COMPLETED")
print("=" * 70)

print("\nGenerated file:")
print("outputs/calendar_hac_regression_results.csv")
