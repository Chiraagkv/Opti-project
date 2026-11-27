import numpy as np
import cvxpy as cp


def solve(R, rt, a):
    S, n = R.shape
    mu = R.mean(0)
    x = cp.Variable(n)
    z = cp.Variable()
    u = cp.Variable(S)
    c_tail = u >= -R @ x - z  # epigraph of the losses above z
    c_ret = mu @ x >= rt
    c_bud = cp.sum(x) <= 1
    c_pos = x >= 0
    prob = cp.Problem(cp.Minimize(z + cp.sum(u) / (a * S)), [c_tail, u >= 0, c_ret, c_bud, c_pos])
    try:
        prob.solve(solver=cp.HIGHS)
    except cp.error.SolverError:
        prob.solve(solver=cp.CLARABEL)
    # cvxpy gives non-negative duals for both >= and <= constraints
    return dict(x=x.value, z=float(z.value), u=u.value, obj=prob.value, lam=c_tail.dual_value,
                g=float(c_ret.dual_value), eta=float(c_bud.dual_value), kap=c_pos.dual_value,
                status=prob.status)


def frontier(R, a, npts):
    rmax = R.mean(0).max()
    if rmax <= 0:
        print("warning: every contract has negative expected return in-sample, using rt = 0 only")
        rts = [0.0]
    else:
        rts = np.linspace(0, 0.8 * rmax, npts)
    out = []
    for rt in rts:
        res = solve(R, rt, a)
        res["rt"] = rt
        out.append(res)
    return out


def cvar(L, a):
    k = int(np.ceil(a * len(L) - 1e-9))
    return np.sort(L)[::-1][:k].mean()
