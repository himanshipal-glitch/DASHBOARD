# Scrap Price Forecaster (PET & Ferrous)

Live dashboard: type today's price → get **next-day** and **7-day** forecasts in two graphs.
Runs pure-NumPy LSTM inference (weights extracted from the trained `.keras` models) —
**no TensorFlow at runtime**, so it fits the Streamlit Community Cloud free tier.

## Files
```
app.py            Streamlit dashboard (two graphs)
infer.py          NumPy LSTM inference (next-day + 7-day)
requirements.txt  streamlit, numpy, pandas, plotly
weights/          extracted model weights (.npz), scalers, backtests
data/             national daily series CSVs (date,price)
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy free (Streamlit Community Cloud)
1. Push this `DASHBOARD/` folder to a GitHub repo.
2. Go to https://share.streamlit.io → **New app** → pick the repo/branch.
3. Set **Main file path** to `app.py` (or `DASHBOARD/app.py` if the folder is nested).
4. Deploy → you get a public URL. Every `git push` auto-redeploys.

## Updating prices
- **In-session:** use the sidebar "Update today's price" — appends and re-forecasts live.
- **Permanent:** append rows to the CSVs in `data/` (columns `date,price`) and push;
  the app reloads them on redeploy.
