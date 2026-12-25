
import pandas as pd
import numpy as np
import statsmodels.api as sm
import os

from statsmodels.stats.outliers_influence import variance_inflation_factor

os.makedirs("outputs", exist_ok=True)

# Load data
df = pd.read_csv(
    "outputs/quality_controlled_daily_data.csv"
)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

y = df["PM25"].to_numpy(dtype=float)

# Model configurations
models = {
    "Full_Model": [
        "Wind_Speed",
        "Temperature",
        "Dew_Point",
        "Pressure"
    ],

    "Without_Temperature": [
        "Wind_Speed",
        "Dew_Point",
        "Pressure"
    ],

    "Without_Dew_Point": [
        "Wind_Speed",
        "Temperature",
        "Pressure"
    ]
}

# Calendar-day index
day_numbers = (
    df["Date"] - pd.Timestamp("1970-01-01")
).dt.days.to_numpy()

def calendar_hac(scores, day_numbers, bandwidth):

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

    bread = np.linalg.inv(
        np.eye(k) * 0 + X_current.T @ X_current
    )

    correction = n / (n - k)

    return correction * bread @ meat @ bread


summary = []
vif_results = []

for model_name, predictors in models.items():

    print("\n" + "=" * 65)
    print(model_name)
    print("=" * 65)

    X_df = df[predictors].copy()
    X_current = sm.add_constant(X_df)

    X = X_current.to_numpy(dtype=float)

    fitted = sm.OLS(y, X).fit()

    # VIF
    for i, variable in enumerate(predictors):

        vif = variance_inflation_factor(
            X_df.to_numpy(dtype=float),
            i
        )

        vif_results.append({
            "Model": model_name,
            "Variable": variable,
            "VIF": vif
        })

    # HAC at 30 calendar days
    scores = X * fitted.resid[:, None]

    covariance = calendar_hac(
        scores,
        day_numbers,
        30
    )

    robust_se = np.sqrt(
        np.diag(covariance)
    )

    robust_t = fitted.params / robust_se

    from scipy.stats import t

    robust_p = 2 * t.sf(
        np.abs(robust_t),
        df=len(y) - len(fitted.params)
    )

    print("R-squared:", round(fitted.rsquared, 4))
    print("Adjusted R-squared:", round(fitted.rsquared_adj, 4))
    print("AIC:", round(fitted.aic, 2))
    print("BIC:", round(fitted.bic, 2))

    print("\nHAC COEFFICIENT RESULTS")

    for name, coef, se, p in zip(
        ["Intercept"] + predictors,
        fitted.params,
        robust_se,
        robust_p
    ):

        print(
            name,
            "| Coefficient:", round(coef, 4),
            "| HAC SE:", round(se, 4),
            "| HAC p-value:", p
        )

    summary.append({
        "Model": model_name,
        "Predictors": ", ".join(predictors),
        "R_Squared": fitted.rsquared,
        "Adjusted_R_Squared": fitted.rsquared_adj,
        "AIC": fitted.aic,
        "BIC": fitted.bic
    })

# Save model comparison
pd.DataFrame(summary).to_csv(
    "outputs/regression_model_comparison.csv",
    index=False
)

pd.DataFrame(vif_results).to_csv(
    "outputs/regression_model_vif_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("REGRESSION MODEL COMPARISON COMPLETED")
print("=" * 65)

print("\nMODEL SUMMARY")
print(pd.DataFrame(summary).round(4).to_string(index=False))

print("\nGenerated files:")
print("1. outputs/regression_model_comparison.csv")
print("2. outputs/regression_model_vif_comparison.csv")
