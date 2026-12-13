import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

df = pd.read_csv("uac_filled.csv", parse_dates=["date"], index_col="date")

for col in ["hhs_care", "discharged"]:
    for lag in [1, 7, 14]:                       # past values
        df[f"{col}_lag{lag}"] = df[col].shift(lag)
    for w in [7, 14]:                            # recent level and variability
        df[f"{col}_mean{w}"] = df[col].rolling(w).mean()
        df[f"{col}_var{w}"] = df[col].rolling(w).var()

# flow pressure: positive means more children coming in than leaving
df["net_pressure"] = df["transferred"] - df["discharged"]
df["net_pressure_7"] = df["net_pressure"].rolling(7).mean()

# calendar effects
df["dayofweek"] = df.index.dayofweek
df["month"] = df.index.month
holidays = USFederalHolidayCalendar().holidays(df.index.min(), df.index.max())
df["is_holiday"] = df.index.isin(holidays).astype(int)

df = df.dropna()    # the first 14 days have no full history
df.to_csv("uac_features.csv")
print(df.shape)