"""
National PET & Ferrous scrap price forecaster — live dashboard.
Type today's price -> get next-day and 7-day forecasts in two separate graphs.
Pure-NumPy LSTM inference (no TensorFlow). Deploy free on Streamlit Community Cloud.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from infer import Model, LOOKBACK, HORIZON

HERE = Path(__file__).resolve().parent
SERIES = {
    "PET recycled scrap (₹35–50 band)": dict(tag="pet3550", csv="06_national_pet_band3550_daily.csv"),
    "Ferrous scrap (national)":         dict(tag="ferrous", csv="07_national_ferrous_daily.csv"),
}
UNIT = "₹/kg"

st.set_page_config(page_title="Scrap Price Forecaster", page_icon="📈", layout="wide")


@st.cache_data(show_spinner=False)
def load_base(csv: str) -> pd.DataFrame:
    df = pd.read_csv(HERE / "data" / csv, parse_dates=["date"]).sort_values("date")[["date", "price"]].dropna()
    full = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full)
    df["price"] = df["price"].interpolate("linear").ffill().bfill()
    return df.rename_axis("date").reset_index()


@st.cache_resource(show_spinner=False)
def get_model(tag: str) -> Model:
    return Model(tag)


# ---------------- pick series ----------------
st.sidebar.title("📈 Scrap Price Forecaster")
name = st.sidebar.radio("Series", list(SERIES.keys()))
cfg = SERIES[name]
tag = cfg["tag"]

base = load_base(cfg["csv"])
model = get_model(tag)

last_date = base["date"].iloc[-1]
last_price = float(base["price"].iloc[-1])
today = pd.Timestamp("today").normalize()

st.sidebar.markdown("### 📅 Forecast as of")
as_of = st.sidebar.date_input("Today's date", value=today.date())
p = st.sidebar.number_input(f"Today's price ({UNIT})", value=round(last_price, 2), step=0.5, format="%.2f")
st.sidebar.caption("Your price becomes the latest point; the 7-day and next-day forecasts run from this date.")

# ---------------- build working series ----------------
# Append today's price as the newest observation, then align the timeline so it ENDS
# on the chosen date -> forecasts are dated forward (e.g. July). Uses the real recent
# price history (shape unchanged); only the calendar labels are shifted to be current.
as_of_ts = pd.Timestamp(as_of)
vals = np.append(base["price"].to_numpy(), float(p))
dates = pd.date_range(end=as_of_ts, periods=len(vals), freq="D")
work = pd.DataFrame({"date": dates, "price": vals})

fc = model.forecast(work["price"].to_numpy(), work["date"])
cur_date = work["date"].iloc[-1]
cur_price = float(work["price"].iloc[-1])
hist = work.tail(120)

# ---------------- header ----------------
st.title(name)
st.caption(f"Latest price: **{cur_price:.2f} {UNIT}** as of **{cur_date.date()}** · "
           f"forecasting **{(cur_date + pd.Timedelta(days=1)).date()} → "
           f"{(cur_date + pd.Timedelta(days=7)).date()}**.")
st.caption(f"ℹ️ Timeline is shifted so your latest price shows as {cur_date.date()}; "
           f"the underlying series shape is the real national data (last true point {last_date.date()}).")


def base_fig(title):
    f = go.Figure()
    f.add_trace(go.Scatter(x=hist["date"], y=hist["price"], mode="lines",
                           line=dict(color="black", width=1.6), name="Actual"))
    f.update_layout(title=title, height=420, margin=dict(l=10, r=10, t=50, b=10),
                    legend=dict(orientation="h", y=1.1), yaxis_title=UNIT,
                    hovermode="x unified", plot_bgcolor="rgba(0,0,0,0)")
    return f


g1, g2 = st.columns(2)

# ===== GRAPH 1: next-day =====
nd_val = fc["nextday"]
nd_date = fc["nextday_date"]
up1 = nd_val >= cur_price
f1 = base_fig("① Next-day forecast")
f1.add_trace(go.Scatter(x=[cur_date, nd_date], y=[cur_price, nd_val], mode="lines",
                        line=dict(color="#1f77b4", width=2, dash="dot"), showlegend=False))
f1.add_trace(go.Scatter(x=[nd_date], y=[nd_val], mode="markers+text",
                        marker=dict(color=("green" if up1 else "red"), size=13, symbol="diamond"),
                        text=[f" {nd_val:.2f}"], textposition="middle right", name="Next-day"))
g1.plotly_chart(f1, use_container_width=True)
g1.metric(f"Next-day ({nd_date.date()})", f"{nd_val:.2f} {UNIT}", f"{nd_val - cur_price:+.2f}")

# ===== GRAPH 2: 7-day =====
path = fc["path"]
up7 = path[-1] >= cur_price
col = "green" if up7 else "red"
fx, fy = list(fc["dates"]), list(path)
f2 = base_fig("② 7-day forecast")
f2.add_trace(go.Scatter(x=[cur_date] + fx, y=[cur_price] + fy, mode="lines+markers",
                        line=dict(color=col, width=2.4, dash="dot"),
                        marker=dict(size=7), name="7-day"))
g2.plotly_chart(f2, use_container_width=True)
tbl = pd.DataFrame({"Date": [d.date() for d in fc["dates"]],
                    "Day": range(1, HORIZON + 1),
                    f"Forecast ({UNIT})": np.round(path, 2),
                    "vs today": [f"{v - cur_price:+.2f}" for v in path]})
g2.dataframe(tbl, use_container_width=True, hide_index=True)

st.caption("Pure-NumPy LSTM inference from the trained national models — no TensorFlow needed at runtime.")
