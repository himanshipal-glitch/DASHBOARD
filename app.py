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

base_last = base["date"].iloc[-1]
base_price = float(base["price"].iloc[-1])

# ---------------- extend with REAL recent prices (honest: true dates, no shifting) ----------------
st.sidebar.markdown("### 📈 Update data")
st.sidebar.caption(f"Real data ends **{base_last.date()}**. Upload recent daily prices to extend it — "
                   f"forecasts are always dated from the last real day, never faked.")
up = st.sidebar.file_uploader("Recent prices CSV (columns: date,price)", type="csv")

work = base.copy()
interp_days, up_rows = 0, 0
if up is not None:
    try:
        add = pd.read_csv(up)
        add.columns = [c.strip().lower() for c in add.columns]
        add = add[["date", "price"]].copy()
        add["date"] = pd.to_datetime(add["date"])
        add = add.dropna().sort_values("date")
        up_rows = len(add)
        merged = pd.concat([base, add]).drop_duplicates("date", keep="last").sort_values("date")
        full = pd.date_range(merged["date"].min(), merged["date"].max(), freq="D")
        merged = merged.set_index("date").reindex(full)
        interp_days = int(merged["price"].isna().sum())
        merged["price"] = merged["price"].interpolate("linear").ffill().bfill()
        work = merged.rename_axis("date").reset_index()
    except Exception as e:
        st.sidebar.error(f"Couldn't read that CSV: {e}")

fc = model.forecast(work["price"].to_numpy(), work["date"])
cur_date = work["date"].iloc[-1]
cur_price = float(work["price"].iloc[-1])
hist = work.tail(120)

# ---------------- header ----------------
st.title(name)
st.caption(f"Last **real** data point: **{cur_price:.2f} {UNIT}** on **{cur_date.date()}** · "
           f"forecasting **{(cur_date + pd.Timedelta(days=1)).date()} → "
           f"{(cur_date + pd.Timedelta(days=7)).date()}**.")
if up is not None and up_rows:
    st.success(f"Extended with {up_rows} uploaded rows"
               + (f" ({interp_days} missing days linearly interpolated)." if interp_days else "."))
if (pd.Timestamp("today").normalize() - cur_date).days > 20:
    st.warning(f"⚠️ Data ends {cur_date.date()} — {(pd.Timestamp('today').normalize() - cur_date).days} days "
               f"behind today. Forecasts are dated from the last real day. To see genuine forecasts for "
               f"**today onward**, upload recent daily prices in the sidebar.")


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
