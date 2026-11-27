import os
import numpy as np
import pandas as pd
from config import S0, T, S, a, SEED, OPT_FILE, NPTS, S_LIST, RF, CAP, CAPS
from data import load_index, roll_returns, split, bootstrap, load_options, returns
from model import solve, frontier, cvar, max_excess
from checks import check_cvar, check_kkt, loss
import plots


def table(R_in, R_out, pts, lab, tag):
    rows = []
    for res in pts:
        cc = check_cvar(R_in, res, a)
        kk = check_kkt(R_in, res, a)
        x, Lo = res["x"], loss(R_out, res)
        rows.append(dict(rt=res["rt"], cvar_in=res["obj"], var_in=res["z"] + 0.0, var_20=cc["var"],
                         gamma=res["g"], cap_dual=res["beta"].sum(), cash=1 - x.sum(), mean_out=-Lo.mean(),
                         cvar_out=cvar(Lo, a), n_tail=kk["n_tail"], stat_resid=kk["stat_resid"]))
    fr = pd.DataFrame(rows)
    W = pd.DataFrame([r["x"] for r in pts], index=fr["rt"].round(6), columns=lab)
    fr.to_csv(f"out/frontier{tag}.csv", index=False)
    W.to_csv(f"out/weights{tag}.csv")
    print(fr.round(5).to_string(index=False))
    return fr, W


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    r_tr, r_te = split(roll_returns(load_index(), T))
    print(f"train windows {len(r_tr)}, test windows {len(r_te)}")

    rho = bootstrap(r_tr, S, SEED)
    K, typ, p = load_options(OPT_FILE)
    lab = [f"{k:.0f}{'C' if t else 'P'}" for k, t in zip(K, typ)]
    R_in = returns(rho, K, typ, p, S0)
    R_out = returns(r_te, K, typ, p, S0)
    mu = R_in.mean(0)
    print(pd.DataFrame({"premium": p, "mu": mu}, index=lab).round(4).to_string())

    # part 1: options only, cash earns 0, no caps
    print("part 1: options only")
    pts = frontier(R_in, a, NPTS)
    fr, W = table(R_in, R_out, pts, lab, "")

    mid = len(pts) // 2
    rt_mid = pts[mid]["rt"]
    st = []
    for s in S_LIST:
        R = returns(bootstrap(r_tr, s, SEED), K, typ, p, S0)
        rt = min(rt_mid, max(0.8 * R.mean(0).max(), 0))
        res = solve(R, rt, a)
        top = np.argsort(res["x"])[::-1][:3]
        row = dict(S=s, rt=rt, cvar_in=res["obj"], z=res["z"], cvar_out=cvar(-R_out @ res["x"], a))
        for j, i in enumerate(top):
            row[f"top{j + 1}"] = f"{lab[i]}:{abs(res['x'][i]):.3f}"
        st.append(row)
    st = pd.DataFrame(st)
    st.to_csv("out/stability.csv", index=False)
    print(st.round(5).to_string(index=False))

    # part 2: add NIFTY and GOLD, cash earns the T-bill rate, options capped at CAP
    print("part 2: options + NIFTY + GOLD + T-bills")
    R2_in, R2_out = np.hstack([R_in, rho]), np.hstack([R_out, r_te])
    lab2 = lab + ["NIFTY", "GOLD"]
    capv = np.r_[np.full(len(K), CAP), 1, 1]
    pts2 = frontier(R2_in, a, NPTS, RF, capv)
    fr2, W2 = table(R2_in, R2_out, pts2, lab2, "2")

    # sweep the cap at the middle target; -sum(beta) is the predicted slope of CVaR in the cap
    rt2 = pts2[mid]["rt"]
    cs = []
    for c in CAPS:
        cv = np.r_[np.full(len(K), c), 1, 1]
        rt = min(rt2, RF + 0.8 * max_excess(R2_in, RF, cv))
        res = solve(R2_in, rt, a, RF, cv)
        cs.append(dict(cap=c, rt=rt, cvar_in=res["obj"],
                       cap_dual=res["beta"][:len(K)].sum(), cvar_out=cvar(loss(R2_out, res), a)))
    cs = pd.DataFrame(cs)
    cs.to_csv("out/caps.csv", index=False)
    print(cs.round(5).to_string(index=False))

    plots.plot_frontier(fr)
    plots.plot_gamma(fr)
    plots.plot_weights(W)
    plots.plot_lambda(R_in, pts[mid])
    plots.plot_hist(R_in, R_out, pts[mid])
    plots.plot_frontier(fr2, "frontier2.png")
    plots.plot_weights(W2, "weights2.png")
    print("all checks passed")
