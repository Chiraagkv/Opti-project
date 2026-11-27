import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"out/{name}", dpi=150)
    plt.close(fig)


def plot_frontier(fr, name="frontier.png"):
    fig, ax = plt.subplots()
    ax.plot(fr["cvar_in"], fr["rt"], "o-", label="in-sample")
    ax.plot(fr["cvar_out"], fr["mean_out"], "s-", label="out-of-sample")
    ax.set_xlabel("CVaR 0.05")
    ax.set_ylabel("expected return")
    ax.set_title("Mean-CVaR frontier")
    ax.legend()
    save(fig, name)


def plot_gamma(fr):
    fig, ax = plt.subplots()
    ax.plot(fr["rt"], fr["gamma"], "o-")
    ax.set_xlabel("target return rt")
    ax.set_ylabel("gamma")
    ax.set_title("Dual of the return constraint")
    save(fig, "gamma.png")


def plot_weights(W, name="weights.png"):
    W = W.loc[:, (W > 1e-6).any()]
    fig, ax = plt.subplots(figsize=(8, 5))
    pos = np.arange(len(W))
    bot = np.zeros(len(W))
    for c in W.columns:
        ax.bar(pos, W[c], bottom=bot, label=c)
        bot += W[c].values
    ax.bar(pos, 1 - bot, bottom=bot, color="lightgrey", label="cash")
    ax.set_xticks(pos, [f"{r:.3f}" for r in W.index], rotation=45)
    ax.set_xlabel("target return rt")
    ax.set_ylabel("weight")
    ax.set_title("Portfolio weights along the frontier")
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    save(fig, name)


def plot_lambda(R, res):
    L = -R @ res["x"]
    i = np.argsort(L)
    fig, ax = plt.subplots()
    ax.plot(L[i], color="C0")
    ax.axhline(res["z"], color="k", ls="--", lw=1, label="zeta*")
    k = np.searchsorted(L[i], res["z"])
    ax.axvline(k, color="grey", ls=":", lw=1)
    ax.set_xlabel("scenario (sorted by loss)")
    ax.set_ylabel("portfolio loss")
    ax2 = ax.twinx()
    ax2.step(np.arange(len(L)), res["lam"][i], color="C3", where="mid")
    ax2.set_ylabel("lambda", color="C3")
    ax.set_title("Tail duals on the sorted losses")
    ax.legend(loc="upper left")
    save(fig, "lambda.png")


def plot_hist(R_in, R_out, res):
    fig, ax = plt.subplots()
    ax.hist(R_in @ res["x"], bins=40, alpha=0.5, density=True, label="in-sample")
    ax.hist(R_out @ res["x"], bins=40, alpha=0.5, density=True, label="out-of-sample")
    ax.axvline(-res["z"], color="k", ls="--", label="-VaR")
    ax.set_xlabel("portfolio return")
    ax.set_ylabel("density")
    ax.set_title("Return distribution at the middle frontier point")
    ax.legend()
    save(fig, "hist.png")
