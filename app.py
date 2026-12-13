import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.stats import norm
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")
st.set_page_config(page_title="UAC Care Load Forecasting", layout="wide")

# ------------------------------------------------------------------ data
@st.cache_data
def load():
    d = pd.read_csv("uac_filled.csv", parse_dates=["date"], index_col="date").asfreq("D")
    return d, pd.read_csv("results_all_models.csv")

df, results = load()
WINDOW = 180
MODELS = ["Naive", "Moving average (7d)", "Exponential smoothing", "SARIMA"]

@st.cache_data
def forecast(column, model, horizon):
    """Forecast `horizon` days after the last date. Returns DataFrame: mean, lower, upper."""
    y = df[column].astype(float).iloc[-WINDOW:]
    h = np.arange(1, horizon + 1)
    if model == "SARIMA":
        fc = SARIMAX(y, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7)).fit(disp=False).get_forecast(horizon)
        out = pd.DataFrame({"mean": fc.predicted_mean})
        ci = fc.conf_int()
        out["lower"], out["upper"] = ci.iloc[:, 0], ci.iloc[:, 1]
        return out.clip(lower=0)
    if model == "Naive":
        mean = np.repeat(y.iloc[-1], horizon)
    elif model == "Moving average (7d)":
        mean = np.repeat(y.iloc[-7:].mean(), horizon)
    else:
        mean = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                    seasonal_periods=7).fit().forecast(horizon).values
    # approximate interval: typical size of h-day changes in the last 180 days
    sigma = np.array([(y - y.shift(k)).std() for k in h])
    idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=horizon)
    return pd.DataFrame({"mean": mean, "lower": mean - 1.96 * sigma, "upper": mean + 1.96 * sigma},
                        index=idx).clip(lower=0)

def draw(ax, history, fcs, ylabel):
    ax.plot(history.index, history.values, color="black", lw=1.5, label="Actual")
    for name, f in fcs.items():
        line, = ax.plot(f.index, f["mean"], lw=2, label=name)
        ax.fill_between(f.index, f["lower"], f["upper"], color=line.get_color(), alpha=0.15)
    ax.set_ylabel(ylabel); ax.legend(loc="upper left"); ax.grid(alpha=0.3)

# ------------------------------------------------------------------ sidebar
st.sidebar.title("Controls")
horizon = st.sidebar.slider("Forecast horizon (days)", 1, 30, 14)
chosen = st.sidebar.multiselect("Models to show (toggle)", MODELS, default=["SARIMA"])
capacity = st.sidebar.number_input("Capacity threshold (children in care)", 1000, 20000, 2550, 50,
                                   help="Placeholder: replace with the real bed capacity.")
history_days = st.sidebar.slider("History to display (days)", 30, 365, 120)
if not chosen:
    st.warning("Select at least one model in the sidebar."); st.stop()

st.title("Predictive Forecasting of Care Load & Placement Demand")
st.caption(f"HHS Unaccompanied Children Program. Data ends {df.index[-1].date()}; forecasts start the next day.")

# ------------------------------------------------------------------ KPI cards
main = "SARIMA" if "SARIMA" in chosen else chosen[0]
care_fc = forecast("hhs_care", main, horizon)
last = df["hhs_care"].iloc[-1]
end = care_fc.iloc[-1]
se = max((end["upper"] - end["lower"]) / (2 * 1.96), 1e-6)
breach = 1 - norm.cdf((capacity - end["mean"]) / se)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Children in HHS care (latest)", f"{last:,.0f}")
c2.metric(f"Forecast in {horizon} days ({main})", f"{end['mean']:,.0f}", f"{end['mean'] - last:+,.0f}")
c3.metric("Capacity breach probability (end of horizon)", f"{breach*100:.0f}%")
acc_row = results[(results.target == "hhs_care") & (results.model == main) &
                  (results.horizon == min([1, 7, 14], key=lambda x: abs(x - horizon)))]
if len(acc_row):
    c4.metric("Forecast accuracy (nearest tested horizon)", f"{100 - acc_row.MAPE.iloc[0]:.1f}%")

tab1, tab2, tab3, tab4 = st.tabs(["Care load forecast", "Discharge demand",
                                  "Model comparison", "Scenario comparison"])

# ------------------------------------------------------------------ tab 1
with tab1:
    fcs = {m: forecast("hhs_care", m, horizon) for m in chosen}
    fig, ax = plt.subplots(figsize=(11, 4.5))
    draw(ax, df["hhs_care"].iloc[-history_days:], fcs, "Children in HHS care")
    ax.axhline(capacity, color="red", ls="--", label="Capacity")
    ax.legend(loc="upper left"); st.pyplot(fig)
    st.caption("Shaded bands are 95% confidence intervals. SARIMA uses its model-based interval; "
               "other models use an approximate interval from past changes.")
    with st.expander("Forecast table"):
        st.dataframe(pd.concat({m: f.round(0) for m, f in fcs.items()}, axis=1))

# ------------------------------------------------------------------ tab 2
with tab2:
    dis_model = st.selectbox("Model for discharges", MODELS, index=2)
    dis = forecast("discharged", dis_model, horizon)
    intake = forecast("transferred", dis_model, horizon)
    colA, colB, colC = st.columns(3)
    colA.metric("Expected discharges over horizon", f"{dis['mean'].sum():,.0f}")
    colB.metric("Expected transfers into HHS", f"{intake['mean'].sum():,.0f}")
    net = intake["mean"].sum() - dis["mean"].sum()
    colC.metric("Net pressure (transfers - discharges)", f"{net:+,.0f}")
    fig, ax = plt.subplots(figsize=(11, 4))
    draw(ax, df["discharged"].iloc[-history_days:].rolling(7).mean(), {"Discharges": dis}, "Discharges per day")
    ax.set_title("Daily discharges (history shown as 7-day average)"); st.pyplot(fig)
    if net > 0:
        st.warning("Intake is expected to exceed discharges: care load may rise.")
    else:
        st.success("Discharges are expected to keep pace with intake.")
    st.caption("Discharge counts are small and noisy, so expect wide intervals.")

# ------------------------------------------------------------------ tab 3
with tab3:
    tgt = st.radio("Target", ["hhs_care", "discharged"], horizontal=True)
    metric = st.selectbox("Metric", ["MAE", "RMSE", "MAPE"])
    t = results[results.target == tgt].pivot(index="model", columns="horizon", values=metric).round(2)
    st.dataframe(t.style.highlight_min(axis=0, color="#b6e3b6"))
    st.bar_chart(t)
    st.caption("Walk-forward test from 1 Jul 2025. Lower is better; green = best model per horizon.")

# ------------------------------------------------------------------ tab 4
with tab4:
    st.write("Compare what-if scenarios against the baseline forecast.")
    s1, s2 = st.columns(2)
    surge = s1.slider("Surge: extra children arriving per day", 0, 100, 20)
    faster = s2.slider("Faster discharge: extra discharges per day", 0, 100, 20)
    base = forecast("hhs_care", main, horizon)
    days = np.arange(1, horizon + 1)
    scen = {"Baseline": base["mean"],
            f"Surge (+{surge}/day)": base["mean"] + surge * days,
            f"Faster discharge (+{faster}/day)": (base["mean"] - faster * days).clip(lower=0)}
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(df["hhs_care"].iloc[-history_days:], color="black", label="Actual")
    for name, s in scen.items():
        ax.plot(base.index, s, lw=2, label=name)
    ax.axhline(capacity, color="red", ls="--", label="Capacity")
    ax.legend(loc="upper left"); ax.grid(alpha=0.3); st.pyplot(fig)
    summary = pd.DataFrame({"Care load at end of horizon": {k: round(v.iloc[-1]) for k, v in scen.items()}})
    summary["Over capacity?"] = summary.iloc[:, 0] > capacity
    st.dataframe(summary)