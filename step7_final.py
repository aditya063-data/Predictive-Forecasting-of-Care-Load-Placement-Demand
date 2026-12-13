import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.statespace.sarimax import SARIMAX
warnings.filterwarnings("ignore")

# ---------- 1. combine all model results ----------
allres = pd.concat([pd.read_csv("results_baseline.csv"),
                    pd.read_csv("results_statistical.csv"),
                    pd.read_csv("results_ml.csv")], ignore_index=True)
best = allres.loc[allres.groupby(["target", "horizon"])["MAE"].idxmin()]
print("BEST MODEL PER TARGET AND HORIZON"); print(best.round(2).to_string(index=False))
allres.to_csv("results_all_models.csv", index=False)

# ---------- 2. SARIMA walk-forward with confidence intervals ----------
df = pd.read_csv("uac_filled.csv", parse_dates=["date"], index_col="date").asfreq("D")
y = df["hhs_care"].astype(float)
test_start, window, H = pd.Timestamp("2025-07-01"), 180, 14
order, sorder = (1, 1, 1), (1, 0, 1, 7)
mean = np.full((len(y), H), np.nan); se = np.full((len(y), H), np.nan)
params = None
for n, i in enumerate(range(y.index.get_loc(test_start) - H, len(y) - 1)):
    train = y.iloc[i - window + 1: i + 1]
    model = SARIMAX(train, order=order, seasonal_order=sorder)
    if n % 28 == 0:
        params = model.fit(disp=False).params
    fc = model.smooth(params).get_forecast(H)
    mean[i], se[i] = fc.predicted_mean.values, fc.se_mean.values

def at_target(h):                      # forecast made h days earlier, indexed by target day
    m = pd.Series(np.nan, index=y.index); s = m.copy()
    m.iloc[h:], s.iloc[h:] = mean[:-h, h - 1], se[:-h, h - 1]
    return m, s

mask = (y.index >= test_start) & df["is_reported"]
print("\nCONFIDENCE INTERVAL CHECK (95% interval should cover about 95%)")
for h in [1, 7, 14]:
    m, s = at_target(h)
    inside = ((y[mask] >= m[mask] - 1.96 * s[mask]) & (y[mask] <= m[mask] + 1.96 * s[mask])).mean()
    print(f"  {h:>2}-day ahead: {inside*100:.1f}% of actual values inside the interval")

# ---------- 3. KPIs ----------
m7, s7 = at_target(7)
err = (y - m7)[mask]
acc = 100 - (err.abs() / y[mask]).mean() * 100
months = err.abs().groupby(err.index.to_period("M")).mean()
stability = 1 - months.std() / months.mean()
print("\nKPIs (HHS care, SARIMA)")
print(f"  Forecast accuracy, 7 days ahead : {acc:.2f}%")
print(f"  Forecast stability index        : {stability:.2f}  (monthly MAE: {months.round(1).tolist()})")
print(f"  Robustness, worst month / average MAE : {months.max()/months.mean():.2f}")

# surge = care load rises by at least `rise` children per 7 days (scaled by horizon)
rise = 50
print("\nSURGE WARNING (surge = rise of >=50 children per 7 days)")
leads = []
for h in range(1, H + 1):
    m, _ = at_target(h)
    actual = (y - y.shift(h))[mask] >= rise * h / 7
    alert = (m - y.shift(h))[mask] >= 0.5 * rise * h / 7      # alert at half the surge size
    tp = (actual & alert).sum()
    rec = tp / max(actual.sum(), 1); prec = tp / max(alert.sum(), 1)
    f1 = 2 * rec * prec / max(rec + prec, 1e-9)
    leads.append((h, rec, prec, f1))
    if h in (1, 3, 5, 7, 10, 14):
        print(f"  {h:>2} days ahead: caught {rec*100:3.0f}% of surges, {prec*100:3.0f}% of alerts correct")
good = [h for h, r, p, f in leads if f >= 0.5]
print(f"  Surge lead time (longest horizon with F1 >= 0.5): {max(good) if good else 0} days")

# ---------- 4. future forecast + capacity breach probability ----------
capacity = 2550                               # PLACEHOLDER: replace with the real bed capacity
train = y.iloc[-window:]
fc = SARIMAX(train, order=order, seasonal_order=sorder).fit(disp=False).get_forecast(H)
future = pd.DataFrame({"forecast": fc.predicted_mean, "lower95": fc.conf_int().iloc[:, 0],
                       "upper95": fc.conf_int().iloc[:, 1]})
future["breach_prob"] = 1 - norm.cdf((capacity - future["forecast"]) / fc.se_mean)
print(f"\nNEXT 14 DAYS after {y.index[-1].date()} (assumed capacity = {capacity})")
print(future.round(2).to_string())
future.to_csv("forecast_future.csv")