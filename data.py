import os
import numpy as np
import pandas as pd
import yfinance as yf
from config import TRAIN, TEST, T

CACHE = "data/nifty.csv"


def load_index():
    if os.path.exists(CACHE):
        return pd.read_csv(CACHE, index_col=0, parse_dates=True).iloc[:, 0]
    # yfinance treats end as exclusive
    df = yf.download("^NSEI", start=TRAIN[0], end=pd.Timestamp(TEST[1]) + pd.Timedelta(days=1), auto_adjust=True, progress=False)
    c = df["Close"]
    if isinstance(c, pd.DataFrame):
        c = c.squeeze("columns")
    c = c.dropna()
    c.name = "close"
    c.to_csv(CACHE)
    return c


def roll_returns(c, T):
    return (c.shift(-T) / c - 1).dropna()


def split(r):
    d = r.index
    # window end = start date T rows later, must still be in the train range
    ok = np.zeros(len(r), dtype=bool)
    ok[:-T] = d[T:] <= pd.Timestamp(TRAIN[1])
    tr = (d >= TRAIN[0]) & (d <= TRAIN[1]) & ok
    te = d >= TEST[0]
    return r.values[tr], r.values[te]


def bootstrap(r_tr, S, seed):
    rng = np.random.default_rng(seed)
    return rng.choice(r_tr, size=S, replace=True)


def load_options(path):
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}: fill it from the NSE option chain or set OPT_FILE to the sample file")
    df = pd.read_csv(path)
    return df["strike"].values.astype(float), (df["type"] == "C").values, df["premium"].values.astype(float)


def returns(rho, K, typ, p, S0):
    ST = S0 * (1 + rho)
    P = np.where(typ, np.maximum(ST[:, None] - K, 0), np.maximum(K - ST[:, None], 0))
    return (P - p) / p
