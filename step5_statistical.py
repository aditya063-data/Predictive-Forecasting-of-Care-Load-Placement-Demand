import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
warnings.filterwarnings("ignore")

df = pd.read_csv("uac_filled.csv", parse_dates=["date"], index_col="date").asfreq("D")
test_start = pd.Timestamp("2025-07-01")
horizons = [1, 7, 14]
window = 180      # train on the most recent 180 days
rows = []

for target in ["hhs_care", "discharged"]:
    y = df[target].astype(float)
    preds = {(m, h): pd.Series(np.nan, index=y.index)
             for m in ["ARIMA", "SARIMA", "Exp smoothing"] for h in horizons}
    first = y.index.get_loc(test_start) - max(horizons)
    fitted = {}

    for n, i in enumerate(range(first, len(y) - 1)):
        train = y.iloc[i - window + 1 : i + 1]      # only data up to day i
        fc = {}
        for name, seasonal in [("ARIMA", (0, 0, 0, 0)), ("SARIMA", (1, 0, 1, 7))]:
            model = SARIMAX(train, order=(1, 1, 1), seasonal_order=seasonal)
            if n % 28 == 0:                          # re-estimate every 28 days
                fitted[name] = model.fit(disp=False).params
            fc[name] = model.smooth(fitted[name]).forecast(14)
        fc["Exp smoothing"] = ExponentialSmoothing(
            train, trend="add", damped_trend=True,
            seasonal="add", seasonal_periods=7).fit().forecast(14)

        for name, f in fc.items():
            for h in horizons:
                if i + h < len(y):
                    preds[(name, h)].iloc[i + h] = max(f.iloc[h - 1], 0)

    for (name, h), p in preds.items():
        mask = (df.index >= test_start) & df["is_reported"]
        a, f = y[mask], p[mask]
        err = a - f
        nz = a != 0
        rows.append([target, h, name, err.abs().mean(), np.sqrt((err**2).mean()),
                     (err[nz].abs() / a[nz]).mean() * 100])
    print(target, "done")

res = pd.DataFrame(rows, columns=["target", "horizon", "model", "MAE", "RMSE", "MAPE"])
res = res.sort_values(["target", "horizon", "MAE"], ascending=[False, True, True])
print(res.round(2).to_string(index=False))
res.to_csv("results_statistical.csv", index=False)