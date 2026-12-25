
import pandas as pd
import numpy as np
import os

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import acorr_ljungbox

os.makedirs("outputs", exist_ok=True)

# Load quality-controlled daily data
df = pd.read_csv(
    "outputs/quality_controlled_daily_data.csv"
)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Define dependent and independent variables
target = "PM25"

predictors = [
    "Wind_Speed",
    "Temperature",
    "Dew_Point",
    "Pressure"
]

# Select required columns and remove missing values
data = df[["Date", target] + predictors].dropna().copy()

X = data[predictors]
y = data[target]

# Add intercept
X_constant = sm.add_constant(X)

# Fit multiple linear regression
model = sm.OLS(y, X_constant).fit()

print("\nMULTIPLE LINEAR REGRESSION")
print("=" * 65)

print(model.summary())

# Save coefficient results
coefficients = pd.DataFrame({
    "Variable": model.params.index,
    "Coefficient": model.params.values,
    "Standard_Error": model.bse.values,
    "T_Statistic": model.tvalues.values,
    "P_Value": model.pvalues.values,
    "CI_Lower": model.conf_int()[0].values,
    "CI_Upper": model.conf_int()[1].values
})

coefficients.to_csv(
    "outputs/regression_coefficients.csv",
    index=False
)

# Model fit statistics
print("\nMODEL FIT STATISTICS")
print("R-squared:", round(model.rsquared, 4))
print("Adjusted R-squared:", round(model.rsquared_adj, 4))
print("F-statistic:", round(model.fvalue, 4))
print("Model p-value:", model.f_pvalue)

# VIF analysis
print("\nVARIANCE INFLATION FACTOR")
print("=" * 65)

vif_data = pd.DataFrame()
vif_data["Variable"] = predictors

vif_data["VIF"] = [
    variance_inflation_factor(X.values, i)
    for i in range(X.shape[1])
]

print(vif_data.round(4).to_string(index=False))

vif_data.to_csv(
    "outputs/regression_vif.csv",
    index=False
)

# Residual analysis
residuals = model.resid

print("\nRESIDUAL AUTOCORRELATION")
print("=" * 65)

# The full dataset contains missing calendar days.
# Do not treat separated dates as consecutive.
residual_frame = pd.DataFrame({
    "Date": data["Date"].values,
    "Residual": residuals.values
})

residual_frame["Gap"] = (
    residual_frame["Date"].diff().dt.days.ne(1)
)

residual_frame["Sequence"] = (
    residual_frame["Gap"].cumsum()
)

sequences = [
    group.copy()
    for _, group in residual_frame.groupby("Sequence")
]

longest = max(sequences, key=len)

print("Longest consecutive residual sequence:", len(longest))
print("Start:", longest["Date"].min().date())
print("End:", longest["Date"].max().date())

if len(longest) >= 31:

    residual_lb = acorr_ljungbox(
        longest["Residual"],
        lags=[7, 14, 30],
        return_df=True
    )

    print("\nLJUNG-BOX TEST ON REGRESSION RESIDUALS")
    print(residual_lb.round(6))

    residual_lb.to_csv(
        "outputs/regression_residual_ljung_box.csv"
    )

# Save model diagnostics
diagnostics = pd.DataFrame({
    "Actual_PM25": y.values,
    "Predicted_PM25": model.fittedvalues.values,
    "Residual": residuals.values
})

diagnostics.to_csv(
    "outputs/regression_diagnostics.csv",
    index=False
)

print("\nREGRESSION ANALYSIS COMPLETED")

print("\nGenerated files:")
print("1. outputs/regression_coefficients.csv")
print("2. outputs/regression_vif.csv")
print("3. outputs/regression_diagnostics.csv")
print("4. outputs/regression_residual_ljung_box.csv (if generated)")
