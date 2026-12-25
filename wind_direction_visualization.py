
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv(
    "outputs/quality_controlled_daily_data.csv"
)

# Create output folder
os.makedirs("outputs/figures", exist_ok=True)

# Set plotting style
sns.set_theme(style="whitegrid")

# Wind direction boxplot
plt.figure(figsize=(9, 6))

order = ["NE", "NW", "SE", "cv"]

sns.boxplot(
    data=df,
    x="Wind_Direction",
    y="PM25",
    order=order
)

plt.title(
    "Daily PM2.5 Concentration Across Wind Directions"
)

plt.xlabel("Wind Direction")
plt.ylabel("Daily PM2.5 Concentration (µg/m³)")

plt.tight_layout()

plt.savefig(
    "outputs/figures/wind_direction_boxplot.png",
    dpi=300
)

plt.close()

print("Wind direction visualization completed.")
print("Saved: outputs/figures/wind_direction_boxplot.png")
