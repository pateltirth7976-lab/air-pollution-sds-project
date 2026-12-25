
import pandas as pd
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load cleaned hourly dataset
df = pd.read_csv("outputs/cleaned_hourly_data.csv")

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"])

# Keep records with valid PM2.5 measurements
df = df.dropna(subset=["pm2.5"])

# Create calendar day
df["Day"] = df["Date"].dt.floor("D")

# Aggregate hourly observations into daily observations
daily = df.groupby("Day").agg(
    PM25=("pm2.5", "mean"),
    Temperature=("TEMP", "mean"),
    Dew_Point=("DEWP", "mean"),
    Pressure=("PRES", "mean"),
    Wind_Speed=("Iws", "mean"),
    Wind_Direction=("cbwd", lambda x: x.mode().iloc[0]
                    if not x.mode().empty else None),
    Rain_Hours=("Ir", "sum"),
    Snow_Hours=("Is", "sum"),
    Hourly_Observations=("pm2.5", "count")
).reset_index()

# Rename date column
daily = daily.rename(columns={"Day": "Date"})

# Add season
def get_season(month):
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Autumn"

daily["Season"] = daily["Date"].dt.month.apply(get_season)

# Save all daily observations
daily.to_csv(
    "outputs/daily_data_all.csv",
    index=False
)

# Apply minimum hourly coverage rule
quality_daily = daily[
    daily["Hourly_Observations"] >= 18
].copy()

# Save quality-controlled dataset
quality_daily.to_csv(
    "outputs/quality_controlled_daily_data.csv",
    index=False
)

# Display results
print("\nQUALITY CONTROL COMPLETED")

print("\nHOURLY DATASET")
print("Total hourly observations:", len(df))

print("\nDAILY DATASET BEFORE QUALITY CONTROL")
print("Total days:", len(daily))

print("\nQUALITY CONTROL RULE")
print("Minimum valid hourly observations per day: 18")

print("\nDAILY DATASET AFTER QUALITY CONTROL")
print("Total days retained:", len(quality_daily))
print("Days excluded:", len(daily) - len(quality_daily))

print("\nDATA RETENTION")
print(
    round(len(quality_daily) / len(daily) * 100, 2),
    "%"
)

print("\nSEASONAL OBSERVATION COUNTS")
print(quality_daily["Season"].value_counts())

print("\nQUALITY-CONTROLLED DESCRIPTIVE STATISTICS")
print(
    quality_daily[
        ["PM25", "Temperature", "Dew_Point",
         "Pressure", "Wind_Speed"]
    ].describe().round(2)
)

print("\nMISSING VALUES")
print(quality_daily.isnull().sum())

print("\nFILES GENERATED:")
print("1. outputs/daily_data_all.csv")
print("2. outputs/quality_controlled_daily_data.csv")
