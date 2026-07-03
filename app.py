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

# per-series store of prices the user typed in this session
store_key = f"added_{tag}"
if store_key not in st.session_state:
    st.session_state[store_key] = {}          # {date -> price}

# ---------------- enter today's price ----------------
last_date = base["date"].iloc[-1]
last_price = float(base["price"].iloc[-1])
added = st.session_state[store_key]
cur_last = max(added) if added else last_date

st.sidebar.markdown("### ➕ Update today's price")
d = st.sidebar.date_input("Date", value=(cur_last + pd.Timedelta(days=1)).date())
p = st.sidebar.number_input(f"Price ({UNIT})", value=round(last_price, 2), step=0.5, format="%.2f")
c1, c2 = st.sidebar.columns(2)
if c1.button("Save price", use_container_width=True):
    st.session_state[store_key][pd.Timestamp(d)] = float(p)
    st.rerun()
if c2.button("Clear updates", use_container_width=True):
    st.session_state[store_key] = {}
    st.rerun()
if added:
    st.sidebar.caption(f"{len(added)} price(s) added this session (latest {max(added).date()}).")

# ---------------- build working series ----------------
work = base.copy()
if added:
    add_df = pd.DataFrame({"date": list(added), "price": list(added.values())})
    work = pd.concat([work[~work["date"].isin(add_df["date"])], add_df]).sort_values("date")
    full = pd.date_range(work["date"].min(), work["date"].max(), freq="D")
    work = work.set_index("date").reindex(full)
    work["price"] = work["price"].interpolate("linear").ffill().bfill()
    work = work.rename_axis("date").reset_index()

fc = model.forecast(work["price"].to_numpy(), work["date"])
cur_date = work["date"].iloc[-1]
cur_price = float(work["price"].iloc[-1])
hist = work.tail(120)

# ---------------- header ----------------
st.title(name)
st.caption(f"Latest price: **{cur_price:.2f} {UNIT}** on **{cur_date.date()}** · "
           f"enter today's price in the sidebar to refresh both forecasts.")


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
