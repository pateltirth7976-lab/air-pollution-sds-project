import os
import numpy as np
import pandas as pd

# -----------------------------------------
# 1. PROJECT SETTINGS
# -----------------------------------------

DATA_FILE = "data/PRSA_data_2010.1.1-2014.12.31.csv"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------------------
# 2. LOAD DATASET
# -----------------------------------------

print("\nAIR POLLUTION DATA ANALYSIS")
print("=" * 55)

df = pd.read_csv(DATA_FILE)
df.columns = df.columns.str.strip()

print("\nDATASET LOADED SUCCESSFULLY")
print("Original rows:", len(df))
print("Original columns:", len(df.columns))

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nFIRST FIVE RECORDS")
print(df.head())

print("\nDATASET INFORMATION")
df.info()

# -----------------------------------------
# 3. CHECK MISSING VALUES
# -----------------------------------------

print("\nMISSING VALUE ANALYSIS")
print("=" * 55)

missing = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Missing_Percentage": (df.isnull().mean() * 100).round(2)
})

print(missing)

missing.to_csv(
    f"{OUTPUT_DIR}/missing_values_report.csv"
)

# -----------------------------------------
# 4. CHECK DUPLICATE RECORDS
# -----------------------------------------

duplicates = df.duplicated().sum()

print("\nDUPLICATE RECORDS:", duplicates)

df = df.drop_duplicates().copy()

# -----------------------------------------
# 5. CREATE DATE COLUMN
# -----------------------------------------

df["Date"] = pd.to_datetime(
    df[["year", "month", "day", "hour"]]
)

df = df.sort_values("Date").reset_index(drop=True)

# -----------------------------------------
# 6. CHECK AND CLEAN PM2.5
# -----------------------------------------

df["pm2.5"] = pd.to_numeric(
    df["pm2.5"], errors="coerce"
)

print("\nPM2.5 MISSING VALUES:",
      df["pm2.5"].isnull().sum())

# Remove records where the main outcome is missing.
# Do not remove valid high pollution observations.
clean = df.dropna(subset=["pm2.5"]).copy()

print("Rows after removing missing PM2.5:",
      len(clean))

# -----------------------------------------
# 7. OUTLIER DETECTION USING IQR
# -----------------------------------------

print("\nOUTLIER DETECTION")
print("=" * 55)

outlier_results = []

for column in ["pm2.5", "DEWP", "TEMP", "PRES", "Iws"]:

    values = pd.to_numeric(
        clean[column], errors="coerce"
    ).dropna()

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    count = ((values < lower) | (values > upper)).sum()

    outlier_results.append({
        "Variable": column,
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Lower_Bound": lower,
        "Upper_Bound": upper,
        "Outlier_Count": count,
        "Outlier_Percentage": count / len(values) * 100
    })

outlier_report = pd.DataFrame(outlier_results)

print(outlier_report.round(3).to_string(index=False))

outlier_report.to_csv(
    f"{OUTPUT_DIR}/outlier_report.csv",
    index=False
)

# We retain valid extreme observations.
# IQR flags are used for investigation, not automatic deletion.

# -----------------------------------------
# 8. CREATE SEASON VARIABLE
# -----------------------------------------

def assign_season(month):

    if month in [12, 1, 2]:
        return "Winter"

    elif month in [3, 4, 5]:
        return "Spring"

    elif month in [6, 7, 8]:
        return "Summer"

    else:
        return "Autumn"


clean["Season"] = clean["month"].apply(assign_season)

# -----------------------------------------
# 9. SAVE CLEANED HOURLY DATA
# -----------------------------------------

clean.to_csv(
    f"{OUTPUT_DIR}/cleaned_hourly_data.csv",
    index=False
)


# -----------------------------------------
# 10. CREATE DAILY DATASET
# -----------------------------------------

# Remove the hour component so observations
# from the same calendar day are combined.

clean["Day"] = clean["Date"].dt.floor("D")

daily = clean.groupby("Day").agg(

    PM25=("pm2.5", "mean"),

    Temperature=("TEMP", "mean"),

    Dew_Point=("DEWP", "mean"),

    Pressure=("PRES", "mean"),

    Wind_Speed=("Iws", "mean"),

    Wind_Direction=(
        "cbwd",
        lambda x: (
            x.mode().iloc[0]
            if not x.mode().empty else np.nan
        )
    ),

    Rain_Hours=("Is", "sum"),

    Snow_Hours=("Ir", "sum"),

    Hourly_Observations=("pm2.5", "count")

).reset_index()

daily = daily.rename(columns={"Day": "Date"})

daily["Year"] = daily["Date"].dt.year
daily["Month"] = daily["Date"].dt.month

daily["Season"] = daily["Month"].apply(assign_season)

daily["Season"] = pd.Categorical(
    daily["Season"],
    categories=["Spring", "Summer", "Autumn", "Winter"],
    ordered=True
)


# -----------------------------------------
# 11. SAVE DAILY DATASET FOR JASP
# -----------------------------------------

daily.to_csv(
    f"{OUTPUT_DIR}/cleaned_daily_data.csv",
    index=False
)

jasp_data = daily.drop(columns=["Date"])

jasp_data.to_csv(
    f"{OUTPUT_DIR}/JASP_air_pollution_data.csv",
    index=False
)

# -----------------------------------------
# 12. DESCRIPTIVE STATISTICS
# -----------------------------------------

print("\nDAILY DATASET SUMMARY")
print("=" * 55)

print("Total daily observations:", len(daily))

print("\nDate range:")
print(daily["Date"].min(), "to", daily["Date"].max())

print("\nDESCRIPTIVE STATISTICS")

print(
    daily[
        ["PM25", "Temperature", "Dew_Point",
         "Pressure", "Wind_Speed"]
    ].describe().round(3)
)

daily[
    ["PM25", "Temperature", "Dew_Point",
     "Pressure", "Wind_Speed"]
].describe().to_csv(
    f"{OUTPUT_DIR}/descriptive_statistics.csv"
)

# -----------------------------------------
# 13. SEASONAL SUMMARY
# -----------------------------------------

season_summary = daily.groupby(
    "Season", observed=False
)["PM25"].agg(
    ["count", "mean", "median", "std", "min", "max"]
).round(3)

print("\nSEASONAL PM2.5 SUMMARY")
print(season_summary)

season_summary.to_csv(
    f"{OUTPUT_DIR}/seasonal_summary.csv"
)

# -----------------------------------------
# 14. FINAL REPORT
# -----------------------------------------

print("\n" + "=" * 55)
print("DATA PREPROCESSING COMPLETED")
print("=" * 55)

print("Hourly records:", len(clean))
print("Daily records:", len(daily))

print("\nFiles generated inside outputs/")

print("- missing_values_report.csv")
print("- outlier_report.csv")
print("- cleaned_hourly_data.csv")
print("- cleaned_daily_data.csv")
print("- JASP_air_pollution_data.csv")
print("- descriptive_statistics.csv")
print("- seasonal_summary.csv")

print("\nNEXT: STATISTICAL HYPOTHESIS TESTING")