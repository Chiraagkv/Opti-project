import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHE = "data/prices.csv"


def load_prices(start, end):
    if os.path.exists(CACHE):
        return pd.read_csv(CACHE, index_col=0, parse_dates=True)
    # yfinance treats end as exclusive
    df = yf.download(["^NSEI", "GOLDBEES.NS"], start=start, end=pd.Timestamp(end) + pd.Timedelta(days=1),
                     auto_adjust=True, progress=False)["Close"]
    c = df[["^NSEI", "GOLDBEES.NS"]].dropna()
    c.columns = ["nifty", "gold"]
    c.to_csv(CACHE)
    return c


def windows(c, T, train, test):
    r = (c.shift(-T) / c - 1).dropna()
    d = r.index
    # a train window must also end inside the train period: its end date is T rows later
    ends_ok = np.zeros(len(r), dtype=bool)
    ends_ok[:-T] = d[T:] <= pd.Timestamp(train[1])
    tr = (d >= train[0]) & (d <= train[1]) & ends_ok
    return r.values[tr], r.values[d >= test[0]]


def bootstrap(r, S, seed):
    return np.random.default_rng(seed).choice(r, size=S, replace=True)


def load_options(path):
    df = pd.read_csv(path)
    return df["strike"].values.astype(float), (df["type"] == "C").values, df["premium"].values.astype(float)


def option_returns(rho, K, typ, p, S0):
    ST = S0 * (1 + rho[:, 0])[:, None]
    P = np.where(typ, np.maximum(ST - K, 0), np.maximum(K - ST, 0))
    return (P - p) / p


def save(fig, ax, xlabel, ylabel, title, name):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(f"out/{name}", dpi=150)
    plt.close(fig)


def plot_frontier(fr, name):
    fig, ax = plt.subplots()
    ax.plot(fr["cvar_in"], fr["rt"], "o-", label="in-sample")
    ax.plot(fr["cvar_out"], fr["mean_out"], "s-", label="out-of-sample")
    ax.legend()
    save(fig, ax, "CVaR 0.05", "expected return", "Mean-CVaR frontier", name)


def plot_gamma(fr):
    fig, ax = plt.subplots()
    ax.plot(fr["rt"], fr["gamma"], "o-")
    save(fig, ax, "target return rt", "gamma", "Dual of the return constraint", "gamma.png")


def plot_weights(W, name):
    W = W.loc[:, (W > 1e-6).any()]
    fig, ax = plt.subplots(figsize=(8, 5))
    pos, bot = np.arange(len(W)), np.zeros(len(W))
    for c in W.columns:
        ax.bar(pos, W[c], bottom=bot, label=c)
        bot += W[c].values
    ax.bar(pos, 1 - bot, bottom=bot, color="lightgrey", label="cash")
    ax.set_xticks(pos, [f"{r:.3f}" for r in W.index], rotation=45)
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    save(fig, ax, "target return rt", "weight", "Portfolio weights along the frontier", name)


def plot_lambda(L, res):
    i = np.argsort(L)
    fig, ax = plt.subplots()
    ax.plot(L[i], color="C0")
    ax.axhline(res["z"], color="k", ls="--", lw=1, label="zeta*")
    ax.axvline(np.searchsorted(L[i], res["z"]), color="grey", ls=":", lw=1)
    ax.legend(loc="upper left")
    ax2 = ax.twinx()
    ax2.step(np.arange(len(L)), res["lam"][i], color="C3", where="mid")
    ax2.set_ylabel("lambda", color="C3")
    save(fig, ax, "scenario (sorted by loss)", "portfolio loss", "Tail duals on the sorted losses", "lambda.png")


def plot_hist(L_in, L_out, res):
    fig, ax = plt.subplots()
    ax.hist(-L_in, bins=40, alpha=0.5, density=True, label="in-sample")
    ax.hist(-L_out, bins=40, alpha=0.5, density=True, label="out-of-sample")
    ax.axvline(-res["z"], color="k", ls="--", label="-VaR")
    ax.legend()
    save(fig, ax, "portfolio return", "density", "Return distribution at the middle frontier point", "hist.png")
