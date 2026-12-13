import pandas as pd
import numpy as np

df = pd.read_csv("uac_filled.csv", parse_dates=["date"], index_col="date")
test_start = "2025-07-01"
rows = []

for target in ["hhs_care", "discharged"]:
    y = df[target]
    for h in [1, 7, 14]:                          # days ahead
        preds = {"Naive": y.shift(h),
                 "Moving avg (7d)": y.rolling(7).mean().shift(h)}
        for name, p in preds.items():
            mask = (df.index >= test_start) & df["is_reported"]
            a, f = y[mask], p[mask]
            err = a - f
            nz = a != 0                           # MAPE can't divide by zero
            rows.append([target, h, name, err.abs().mean(),
                         np.sqrt((err**2).mean()),
                         (err[nz].abs() / a[nz]).mean() * 100])

res = pd.DataFrame(rows, columns=["target", "horizon", "model", "MAE", "RMSE", "MAPE"])
print(res.round(2).to_string(index=False))
res.to_csv("results_baseline.csv", index=False)