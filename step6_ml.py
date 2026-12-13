import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from pandas.tseries.holiday import USFederalHolidayCalendar

df = pd.read_csv("uac_filled.csv", parse_dates=["date"], index_col="date").asfreq("D")
reported = df["is_reported"].copy()

# same features as step 3
X = df.drop(columns="is_reported").copy()
for col in ["hhs_care", "discharged"]:
    for lag in [1, 7, 14]:
        X[f"{col}_lag{lag}"] = df[col].shift(lag)
    for w in [7, 14]:
        X[f"{col}_mean{w}"] = df[col].rolling(w).mean()
        X[f"{col}_var{w}"] = df[col].rolling(w).var()
X["net_pressure"] = df["transferred"] - df["discharged"]
X["net_pressure_7"] = X["net_pressure"].rolling(7).mean()
X["dayofweek"] = df.index.dayofweek
X["month"] = df.index.month
hol = USFederalHolidayCalendar().holidays(df.index.min(), df.index.max())
X["is_holiday"] = df.index.isin(hol).astype(int)

test_start = pd.Timestamp("2025-07-01")
horizons = [1, 7, 14]
models = {
    "Random Forest": lambda: RandomForestRegressor(200, min_samples_leaf=5, random_state=42, n_jobs=-1),
    "Gradient Boosting": lambda: GradientBoostingRegressor(n_estimators=200, max_depth=3,
                                                           learning_rate=0.05, random_state=42),
}
rows = []
for target in ["hhs_care", "discharged"]:
    y = df[target].astype(float)
    for h in horizons:
        goal = (y.shift(-h) - y) if target == "hhs_care" else y.shift(-h)
        origins = np.arange(y.index.get_loc(test_start) - h, len(y) - h)
        for name, make in models.items():
            pred = pd.Series(np.nan, index=y.index)
            for k in range(0, len(origins), 28):          # refit every 28 days
                block = origins[k:k + 28]
                tr = X.iloc[:block[0] - h + 1].join(goal.rename("goal")).dropna()
                m = make().fit(tr.drop(columns="goal"), tr["goal"])
                p = m.predict(X.iloc[block].fillna(0))
                if target == "hhs_care":
                    p = p + y.iloc[block].values
                pred.iloc[block + h] = np.maximum(p, 0)
            mask = (df.index >= test_start) & reported
            a, f = y[mask], pred[mask]
            err = a - f
            nz = a != 0
            rows.append([target, h, name, err.abs().mean(), np.sqrt((err**2).mean()),
                         (err[nz].abs() / a[nz]).mean() * 100])
    print(target, "done")

res = pd.DataFrame(rows, columns=["target", "horizon", "model", "MAE", "RMSE", "MAPE"])
res = res.sort_values(["target", "horizon", "MAE"], ascending=[False, True, True])
print(res.round(2).to_string(index=False))
res.to_csv("results_ml.csv", index=False)