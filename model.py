import numpy as np
import cvxpy as cp

tol = 1e-5


def solve(R, rt, a, rf, cap):
    S, n = R.shape
    Re = R - rf  # excess return over cash, so portfolio return = Re@x + rf
    x, z, u = cp.Variable(n), cp.Variable(), cp.Variable(S)
    c_tail = u >= -Re @ x - rf - z  # epigraph of the losses above z
    c_ret = Re.mean(0) @ x >= rt - rf
    c_bud = cp.sum(x) <= 1
    c_pos = x >= 0
    c_cap = x <= cap
    prob = cp.Problem(cp.Minimize(z + cp.sum(u) / (a * S)), [c_tail, u >= 0, c_ret, c_bud, c_pos, c_cap])
    prob.solve(solver=cp.HIGHS)
    # cvxpy gives non-negative duals for both >= and <= constraints
    return dict(rt=rt, rf=rf, x=x.value, z=float(z.value), obj=prob.value, lam=c_tail.dual_value,
                g=float(c_ret.dual_value), eta=float(c_bud.dual_value), kap=c_pos.dual_value, beta=c_cap.dual_value)


def max_excess(R, rf, cap):
    # best excess mean under the budget and caps: fill caps in order of mean
    mu, left, best = R.mean(0) - rf, 1.0, 0.0
    for i in np.argsort(mu)[::-1]:
        w = min(cap[i], left) if mu[i] > 0 else 0
        best, left = best + w * mu[i], left - w
    return best


def frontier(R, a, npts, rf, cap):
    rts = rf + np.linspace(0, 0.8 * max_excess(R, rf, cap), npts)
    return [solve(R, rt, a, rf, cap) for rt in rts]


def cvar(L, a):
    k = int(np.ceil(a * len(L) - 1e-9))
    return np.sort(L)[::-1][:k].mean()


def loss(R, res):
    return -(R - res["rf"]) @ res["x"] - res["rf"]


def check(R, res, a):
    S = R.shape[0]
    Re = R - res["rf"]
    L, z, lam = loss(R, res), res["z"], res["lam"]
    top = 1 / (a * S)
    assert abs(res["obj"] - cvar(L, a)) < tol, "LP objective is not the mean of the worst a*S losses"
    # stationarity in u_s and in z
    assert (lam >= -tol).all() and (lam <= top + tol).all(), "lam outside [0, 1/(aS)]"
    assert abs(lam.sum() - 1) < tol, "lam does not sum to 1"
    # complementary slackness on the tail constraints
    assert (L[lam > tol] >= z - tol).all(), "lam > 0 on a loss below z"
    assert np.allclose(lam[L > z + tol], top, atol=tol), "lam not at 1/(aS) above z"
    # stationarity in x
    resid = np.abs(res["g"] * Re.mean(0) + Re.T @ lam - res["eta"] + res["kap"] - res["beta"]).max()
    var = np.sort(L)[::-1][int(np.ceil(a * S - 1e-9)) - 1]
    return dict(var=var, n_tail=int((lam > tol).sum()), stat_resid=resid)
