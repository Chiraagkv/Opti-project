import numpy as np
from model import cvar

tol = 1e-5


def loss(R, res):
    return -(R - res["rf"]) @ res["x"] - res["rf"]


def check_cvar(R, res, a):
    L = loss(R, res)
    cv = cvar(L, a)
    assert abs(res["obj"] - cv) < 1e-5, f"cvar mismatch {res['obj']} vs {cv}"
    k = int(np.ceil(a * len(L) - 1e-9))
    return dict(obj=res["obj"], cvar=cv, z=res["z"], var=np.sort(L)[::-1][k - 1])


def check_kkt(R, res, a):
    S, n = R.shape
    Re = R - res["rf"]
    mu = Re.mean(0)
    x, z, lam = res["x"], res["z"], res["lam"]
    g, eta, kap = res["g"], res["eta"], res["kap"]
    L = loss(R, res)
    cap = 1 / (a * S)
    # stationarity in u_s gives 0 <= lam_s <= 1/(aS)
    assert (lam >= -tol).all() and (lam <= cap + tol).all(), "lam out of bounds"
    assert abs(lam.sum() - 1) < tol, f"sum lam = {lam.sum()}"
    assert (L[lam > tol] >= z - tol).all(), "lam > 0 on a loss below z"
    assert np.allclose(lam[L > z + tol], cap, atol=tol), "lam not at cap above z"
    resid = np.abs(g * mu + Re.T @ lam - eta + kap - res["beta"]).max()
    return dict(n_tail=int((lam > tol).sum()), stat_resid=resid)
