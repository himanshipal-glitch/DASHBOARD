"""Pure-NumPy inference for the national PET / Ferrous LSTM forecasters.
No TensorFlow at runtime — weights were extracted from the trained .keras models.
Replicates Keras LSTM math exactly (gate order i,f,c,o; recurrent sigmoid; tanh)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

WEIGHTS = Path(__file__).resolve().parent / "weights"
LOOKBACK, HORIZON = 60, 7
_sig = lambda x: 1.0 / (1.0 + np.exp(-x))


def calendar_features(dates: pd.DatetimeIndex) -> np.ndarray:
    dow, doy = dates.dayofweek.to_numpy(), dates.dayofyear.to_numpy()
    return np.stack([np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7),
                     np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)], axis=1).astype("float64")


def _lstm(x, W, U, b, h=None, c=None):
    """x:(T,in) -> returns full h-sequence (T,units), final (h,c). Keras gate order i,f,c,o."""
    u = U.shape[0]
    h = np.zeros(u) if h is None else h
    c = np.zeros(u) if c is None else c
    seq = np.empty((len(x), u))
    for t in range(len(x)):
        z = x[t] @ W + h @ U + b
        i = _sig(z[:u]); f = _sig(z[u:2*u]); g = np.tanh(z[2*u:3*u]); o = _sig(z[3*u:])
        c = f * c + i * g
        h = o * np.tanh(c)
        seq[t] = h
    return seq, h, c


class Model:
    def __init__(self, tag):
        self.tag = tag
        s = json.loads((WEIGHTS / f"{tag}_scaler.json").read_text())
        self.mu, self.sd = s["mean"], s["std"]
        self.nd = dict(np.load(WEIGHTS / f"{tag}_nextday.npz"))
        self.s7 = dict(np.load(WEIGHTS / f"{tag}_sevenday.npz"))

    def _enc_feats(self, prices, dates):
        scaled = (np.asarray(prices, "float64") - self.mu) / self.sd
        cal = calendar_features(pd.DatetimeIndex(dates))
        return np.concatenate([scaled[:, None], cal], axis=1)

    def forecast(self, prices, dates):
        """prices/dates: full daily history. Returns dict with next-day + 7-day path."""
        prices = np.asarray(prices, "float64")
        dates = pd.DatetimeIndex(dates)
        enc = self._enc_feats(prices, dates)[-LOOKBACK:]

        # ---- next-day ----
        w = self.nd
        _, h, _ = _lstm(enc, w["layers__lstm__cell__vars__0"], w["layers__lstm__cell__vars__1"],
                        w["layers__lstm__cell__vars__2"])
        nd = float(h @ w["layers__dense__vars__0"][:, 0] + w["layers__dense__vars__1"][0])
        nd = nd * self.sd + self.mu

        # ---- 7-day seq2seq ----
        w = self.s7
        _, h, c = _lstm(enc, w["layers__lstm__cell__vars__0"], w["layers__lstm__cell__vars__1"],
                        w["layers__lstm__cell__vars__2"])
        fut = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=HORIZON, freq="D")
        dec_cal = calendar_features(fut)
        seq, _, _ = _lstm(dec_cal, w["layers__lstm_1__cell__vars__0"], w["layers__lstm_1__cell__vars__1"],
                          w["layers__lstm_1__cell__vars__2"], h=h, c=c)
        head_w, head_b = w["layers__time_distributed__layer__vars__0"][:, 0], w["layers__time_distributed__layer__vars__1"][0]
        s7 = (seq @ head_w + head_b) * self.sd + self.mu

        return {"nextday_date": fut[0], "nextday": nd,
                "dates": fut, "path": s7.astype(float)}
