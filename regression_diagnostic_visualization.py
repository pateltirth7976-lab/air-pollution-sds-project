
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import os

# Load quality-controlled daily dataset
df = pd.read_csv(
    "outputs/quality_controlled_daily_data.csv"
)

# Select dependent and independent variables
X = df[
    ["Wind_Speed", "Temperature", "Dew_Point", "Pressure"]
]

y = df["PM25"]

# Add intercept
X = sm.add_constant(X)

# Fit regression model
model = sm.OLS(y, X).fit()

# Calculate fitted values and residuals
fitted_values = model.fittedvalues
residuals = model.resid

# Create output directory
os.makedirs("outputs/figures", exist_ok=True)

# Set plotting style
sns.set_theme(style="whitegrid")

# ---------------------------------------
# PLOT 1: RESIDUALS VS FITTED VALUES
# ---------------------------------------

plt.figure(figsize=(9, 6))

plt.scatter(
    fitted_values,
    residuals,
    alpha=0.5
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title("Residuals vs Fitted Values")
plt.xlabel("Fitted PM2.5 Values")
plt.ylabel("Residuals")

plt.tight_layout()

plt.savefig(
    "outputs/figures/regression_residuals_vs_fitted.png",
    dpi=300
)

plt.close()

# ---------------------------------------
# PLOT 2: NORMAL Q-Q PLOT
# ---------------------------------------

plt.figure(figsize=(9, 6))

sm.qqplot(
    residuals,
    line="45",
    fit=True
)

plt.title("Normal Q-Q Plot of Regression Residuals")

plt.tight_layout()

plt.savefig(
    "outputs/figures/regression_qq_plot.png",
    dpi=300
)

plt.close()

# ---------------------------------------
# COMPLETION MESSAGE
# ---------------------------------------

print("\nREGRESSION DIAGNOSTIC VISUALIZATIONS COMPLETED")
print("=" * 55)

print("\nGenerated figures:")

print("1. Residuals vs Fitted Values")
print("2. Normal Q-Q Plot")

print("\nSaved in outputs/figures/")

print("\nRegression R-squared:", round(model.rsquared, 4))

print("\nVisualization process completed successfully.")
