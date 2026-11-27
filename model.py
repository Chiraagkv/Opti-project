import numpy as np
import cvxpy as cp


def solve(R, rt, a, rf=0.0, cap=None):
    S, n = R.shape
    cap = np.ones(n) if cap is None else cap
    Re = R - rf  # excess return over cash, so portfolio return = Re@x + rf
    mu = Re.mean(0)
    x = cp.Variable(n)
    z = cp.Variable()
    u = cp.Variable(S)
    c_tail = u >= -Re @ x - rf - z  # epigraph of the losses above z
    c_ret = mu @ x >= rt - rf
    c_bud = cp.sum(x) <= 1
    c_pos = x >= 0
    c_cap = x <= cap
    prob = cp.Problem(cp.Minimize(z + cp.sum(u) / (a * S)), [c_tail, u >= 0, c_ret, c_bud, c_pos, c_cap])
    try:
        prob.solve(solver=cp.HIGHS)
    except cp.error.SolverError:
        prob.solve(solver=cp.CLARABEL)
    # cvxpy gives non-negative duals for both >= and <= constraints
    return dict(x=x.value, z=float(z.value), u=u.value, obj=prob.value, lam=c_tail.dual_value,
                g=float(c_ret.dual_value), eta=float(c_bud.dual_value), kap=c_pos.dual_value,
                beta=c_cap.dual_value, rf=rf, cap=cap, status=prob.status)


def max_excess(R, rf, cap):
    # best excess mean under the budget and caps: fill caps in order of mean
    mu, left, best = R.mean(0) - rf, 1.0, 0.0
    for i in np.argsort(mu)[::-1]:
        w = min(cap[i], left) if mu[i] > 0 else 0
        best, left = best + w * mu[i], left - w
    return best


def frontier(R, a, npts, rf=0.0, cap=None):
    cap = np.ones(R.shape[1]) if cap is None else cap
    rmax = max_excess(R, rf, cap)
    if rmax <= 0:
        print("warning: nothing beats cash in-sample, using rt = rf only")
        rts = [rf]
    else:
        rts = rf + np.linspace(0, 0.8 * rmax, npts)
    out = []
    for rt in rts:
        res = solve(R, rt, a, rf, cap)
        res["rt"] = rt
        out.append(res)
    return out


def cvar(L, a):
    k = int(np.ceil(a * len(L) - 1e-9))
    return np.sort(L)[::-1][:k].mean()
