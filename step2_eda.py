import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

daily = pd.read_csv("uac_clean.csv", parse_dates=["date"], index_col="date").asfreq("D")
real = daily[daily["is_reported"]]
cols = ["apprehended", "cbp_custody", "transferred", "hhs_care", "discharged"]

# 1. trends
real[cols].plot(subplots=True, figsize=(12, 10))
plt.tight_layout(); plt.savefig("trends.png"); plt.close()

# 2. trend, weekly pattern, residual (interpolation is for this chart only)
seasonal_decompose(daily["hhs_care"].interpolate("time"), period=7).plot()
plt.savefig("decomposition.png"); plt.close()

# 3. summaries
print(real.groupby(real.index.year)[["hhs_care", "transferred", "discharged"]].mean().round(0))
print(real[cols].corr()["hhs_care"].round(2))

# 4. gaps for modelling: carry the last known value forward
filled = daily.ffill()
print("ADF p-value, original:", adfuller(filled["hhs_care"])[1])
print("ADF p-value, differenced:", adfuller(filled["hhs_care"].diff().dropna())[1])
filled.to_csv("uac_filled.csv")