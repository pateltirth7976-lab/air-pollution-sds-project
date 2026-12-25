
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox

os.makedirs("outputs/figures", exist_ok=True)

# Load quality-controlled daily data
df = pd.read_csv(
    "outputs/quality_controlled_daily_data.csv"
)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# ------------------------------------------------
# CHECK CALENDAR-DAY GAPS
# ------------------------------------------------

print("\nTEMPORAL AUTOCORRELATION ANALYSIS")
print("=" * 60)

date_range = pd.date_range(
    start=df["Date"].min(),
    end=df["Date"].max(),
    freq="D"
)

missing_dates = date_range.difference(df["Date"])

print("\nDATE INFORMATION")
print("First date:", df["Date"].min().date())
print("Last date:", df["Date"].max().date())
print("Observed daily records:", len(df))
print("Missing calendar dates:", len(missing_dates))

# ------------------------------------------------
# IDENTIFY CONSECUTIVE DAILY SEQUENCES
# ------------------------------------------------

df["Gap"] = df["Date"].diff().dt.days.ne(1)

df["Sequence"] = df["Gap"].cumsum()

sequences = [
    group.copy()
    for _, group in df.groupby("Sequence")
]

longest = max(sequences, key=len)

print("\nCONSECUTIVE-DAY SEQUENCES")
print("Number of sequences:", len(sequences))
print("Longest consecutive sequence:", len(longest))
print("Sequence start:", longest["Date"].min().date())
print("Sequence end:", longest["Date"].max().date())

# ------------------------------------------------
# ACF AND LJUNG-BOX TEST
# ------------------------------------------------

pm25 = longest["PM25"].astype(float)

if len(pm25) < 31:
    print("\nNot enough consecutive observations for")
    print("the planned 30-lag autocorrelation analysis.")

else:
    print("\nAUTOCORRELATION FUNCTION")

    max_lags = min(30, len(pm25) // 4)

    acf_values = [
        pm25.autocorr(lag=lag)
        for lag in [1, 2, 3, 7, 14, 30]
        if lag < len(pm25)
    ]

    lag_values = [
        lag for lag in [1, 2, 3, 7, 14, 30]
        if lag < len(pm25)
    ]

    for lag, value in zip(lag_values, acf_values):
        print(
            "Lag", lag,
            "autocorrelation:",
            round(value, 4)
        )

    # Plot ACF
    plt.figure(figsize=(10, 5))

    plot_acf(
        pm25,
        lags=max_lags,
        alpha=0.05
    )

    plt.title("Autocorrelation of Daily PM2.5")
    plt.xlabel("Lag (days)")
    plt.ylabel("Autocorrelation")

    plt.tight_layout()

    plt.savefig(
        "outputs/figures/pm25_autocorrelation.png",
        dpi=300
    )

    plt.close()

    # Ljung-Box test
    selected_lags = [
        lag for lag in [7, 14, 30]
        if lag < len(pm25)
    ]

    lb_result = acorr_ljungbox(
        pm25,
        lags=selected_lags,
        return_df=True
    )

    print("\nLJUNG-BOX TEST")
    print(lb_result.round(6))

    lb_result.to_csv(
        "outputs/ljung_box_results.csv"
    )

    print("\nINTERPRETATION")

    for lag, row in lb_result.iterrows():
        if row["lb_pvalue"] < 0.05:
            print(
                "Lag", lag,
                ": Reject H0 - evidence of autocorrelation."
            )
        else:
            print(
                "Lag", lag,
                ": Fail to reject H0 - insufficient evidence."
            )

    print("\nGenerated files:")
    print("1. outputs/ljung_box_results.csv")
    print("2. outputs/figures/pm25_autocorrelation.png")

print("\nAUTOCORRELATION ANALYSIS COMPLETED")
