import os
import numpy as np
import pandas as pd
import utils
from model import solve, frontier, cvar, loss, check, max_excess

S0 = 25349.65                 # NIFTY spot at the 23-Nov-2026 close, when the option chain was exported
T = 24                        # trading days to expiry (25-Nov to 29-Dec-2026; 24-Nov and 25-Dec are NSE holidays)
S = 400                       # in-sample scenarios
a = 0.05                      # CVaR tail level
SEED = 42
TRAIN = ("2019-01-01", "2023-12-31")
TEST = ("2024-01-01", "2025-12-31")
OPT_FILE = "data/options.csv"
NPTS = 10                     # points on the frontier
S_LIST = [200, 400, 600, 800]
RF = 0.06 * T / 252           # part 2: 6% T-bill yield over T days
CAP = 0.15                    # part 2: max weight per option contract
CAPS = [0.10, 0.15, 0.20, 0.30, 1.0]


def caps_vec(c, n):
    # per-asset caps: c on each of the n options, 1 on NIFTY and GOLD
    return np.r_[np.full(n, c), 1, 1]


def table(R_in, R_out, pts, lab, tag):
    rows = []
    for res in pts:
        ck = check(R_in, res, a)
        Lo = loss(R_out, res)
        rows.append(dict(rt=res["rt"], cvar_in=res["obj"], var_in=res["z"] + 0.0, var_20=ck["var"],
                         gamma=res["g"], cap_dual=res["beta"].sum(), cash=1 - res["x"].sum(), mean_out=-Lo.mean(),
                         cvar_out=cvar(Lo, a), n_tail=ck["n_tail"], stat_resid=ck["stat_resid"]))
    fr = pd.DataFrame(rows)
    W = pd.DataFrame([r["x"] for r in pts], index=fr["rt"].round(6), columns=lab)
    fr.to_csv(f"out/frontier{tag}.csv", index=False)
    W.to_csv(f"out/weights{tag}.csv")
    print(fr.round(5).to_string(index=False))
    return fr, W


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    r_tr, r_te = utils.windows(utils.load_prices(TRAIN[0], TEST[1]), T, TRAIN, TEST)
    print(f"train windows {len(r_tr)}, test windows {len(r_te)}")

    rho = utils.bootstrap(r_tr, S, SEED)
    K, typ, p = utils.load_options(OPT_FILE)
    n = len(K)
    lab = [f"{k:.0f}{'C' if t else 'P'}" for k, t in zip(K, typ)]
    R_in = utils.option_returns(rho, K, typ, p, S0)
    R_out = utils.option_returns(r_te, K, typ, p, S0)
    print(pd.DataFrame({"premium": p, "mu": R_in.mean(0)}, index=lab).round(4).to_string())

    # part 1: options only, cash earns 0, no caps
    print("part 1: options only")
    pts = frontier(R_in, a, NPTS, 0.0, np.ones(n))
    fr, W = table(R_in, R_out, pts, lab, "")

    mid = NPTS // 2
    st = []
    for s in S_LIST:
        R = utils.option_returns(utils.bootstrap(r_tr, s, SEED), K, typ, p, S0)
        res = solve(R, min(pts[mid]["rt"], 0.8 * R.mean(0).max()), a, 0.0, np.ones(n))
        row = dict(S=s, rt=res["rt"], cvar_in=res["obj"], z=res["z"], cvar_out=cvar(loss(R_out, res), a))
        for j, i in enumerate(np.argsort(res["x"])[::-1][:3]):
            row[f"top{j + 1}"] = f"{lab[i]}:{abs(res['x'][i]):.3f}"
        st.append(row)
    st = pd.DataFrame(st)
    st.to_csv("out/stability.csv", index=False)
    print(st.round(5).to_string(index=False))

    # part 2: add NIFTY and GOLD, cash earns the T-bill rate, options capped at CAP
    print("part 2: options + NIFTY + GOLD + T-bills")
    R2_in, R2_out = np.hstack([R_in, rho]), np.hstack([R_out, r_te])
    pts2 = frontier(R2_in, a, NPTS, RF, caps_vec(CAP, n))
    fr2, W2 = table(R2_in, R2_out, pts2, lab + ["NIFTY", "GOLD"], "2")

    # sweep the cap at the middle target; -sum(beta) is the slope of the optimal CVaR in the cap
    cs = []
    for c in CAPS:
        cv = caps_vec(c, n)
        res = solve(R2_in, min(pts2[mid]["rt"], RF + 0.8 * max_excess(R2_in, RF, cv)), a, RF, cv)
        cs.append(dict(cap=c, rt=res["rt"], cvar_in=res["obj"], cap_dual=res["beta"][:n].sum(),
                       cvar_out=cvar(loss(R2_out, res), a)))
    cs = pd.DataFrame(cs)
    cs.to_csv("out/caps.csv", index=False)
    print(cs.round(5).to_string(index=False))

    utils.plot_frontier(fr, "frontier.png")
    utils.plot_gamma(fr)
    utils.plot_weights(W, "weights.png")
    utils.plot_lambda(loss(R_in, pts[mid]), pts[mid])
    utils.plot_hist(loss(R_in, pts[mid]), loss(R_out, pts[mid]), pts[mid])
    utils.plot_frontier(fr2, "frontier2.png")
    utils.plot_weights(W2, "weights2.png")
    print("all checks passed")
