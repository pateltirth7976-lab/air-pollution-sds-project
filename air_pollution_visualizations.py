
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -----------------------------------------
# 1. LOAD CLEANED DAILY DATA
# -----------------------------------------

df = pd.read_csv("outputs/cleaned_daily_data.csv")

os.makedirs("outputs/figures", exist_ok=True)

sns.set_theme(style="whitegrid")

# -----------------------------------------
# 2. PM2.5 DISTRIBUTION
# -----------------------------------------

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="PM25",
    bins=40,
    kde=True
)

plt.title("Distribution of Daily PM2.5 Concentration")
plt.xlabel("PM2.5 (µg/m³)")
plt.ylabel("Number of Days")

plt.tight_layout()

plt.savefig(
    "outputs/figures/pm25_distribution.png",
    dpi=300
)

plt.close()

# -----------------------------------------
# 3. SEASONAL BOXPLOT
# -----------------------------------------

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Season",
    y="PM25",
    order=["Spring", "Summer", "Autumn", "Winter"]
)

plt.title("Seasonal Variation in PM2.5 Concentration")
plt.xlabel("Season")
plt.ylabel("PM2.5 (µg/m³)")

plt.tight_layout()

plt.savefig(
    "outputs/figures/seasonal_pm25_boxplot.png",
    dpi=300
)

plt.close()

# -----------------------------------------
# 4. MONTHLY POLLUTION TREND
# -----------------------------------------

df["Date"] = pd.to_datetime(df["Date"])

monthly = (
    df.set_index("Date")["PM25"]
    .resample("ME")
    .mean()
)

plt.figure(figsize=(12, 5))

plt.plot(
    monthly.index,
    monthly.values,
    marker="o",
    linewidth=1
)

plt.title("Monthly Average PM2.5 Concentration (2010–2014)")
plt.xlabel("Month")
plt.ylabel("PM2.5 (µg/m³)")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "outputs/figures/monthly_pm25_trend.png",
    dpi=300
)

plt.close()

# -----------------------------------------
# 5. CORRELATION HEATMAP
# -----------------------------------------

variables = [
    "PM25",
    "Temperature",
    "Dew_Point",
    "Pressure",
    "Wind_Speed"
]

correlation = df[variables].corr(method="spearman")

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0
)

plt.title("Spearman Correlation Between Pollution and Weather")

plt.tight_layout()

plt.savefig(
    "outputs/figures/spearman_correlation_heatmap.png",
    dpi=300
)

plt.close()

# -----------------------------------------
# 6. SAVE CORRELATION MATRIX
# -----------------------------------------

correlation.to_csv(
    "outputs/spearman_correlation_matrix.csv"
)

print("\nEXPLORATORY DATA ANALYSIS COMPLETED")

print("\nGenerated graphs:")

print("1. PM2.5 Distribution")
print("2. Seasonal PM2.5 Boxplot")
print("3. Monthly PM2.5 Trend")
print("4. Spearman Correlation Heatmap")

print("\nAll graphs saved in outputs/figures/")
