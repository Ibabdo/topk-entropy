"""Curved ("log-quadratic") mass-matched tail for top-K entropy reconstruction.

Unseen tail model, for ranks j = K+1..V, with x_j = ln(j/K):
    ln p_j = ln p_(K) - gamma * x_j - (c/2) * x_j^2
c >= 0 is a fixed curvature constant (the log-log slope steepens as gamma + c*x).
gamma >= 0 is solved per token so that sum_j p_j equals the observed missing mass q.
c = 0 recovers the handover's Zipf-match tail. If no gamma >= 0 matches the mass at curvature c,
c is lowered at gamma = 0 until it does. The result is clamped to the exact [H_min, H_max] bounds.

Everything is vectorised over tokens (bisection in numpy), so it runs over many tokens at once.
"""
import numpy as np

_GRID_CACHE = {}


def _grid(K, V, exact_n=512, n_log=1500):
    """Nodes x_j = ln(j/K) and weights w_j such that sum_{j=K+1}^V f(j) ~= sum_k w_k f(j_k)."""
    key = (K, V, exact_n, n_log)
    if key in _GRID_CACHE:
        return _GRID_CACHE[key]
    M = min(V, K + exact_n)
    j_ex = np.arange(K + 1, M + 1, dtype=np.float64)
    xs, ws = [np.log(j_ex / K)], [np.ones_like(j_ex)]
    if M < V:
        # sum over j in (M, V] ~= integral over [M+0.5, V+0.5]; trapezoid in u = ln j
        u = np.linspace(np.log(M + 0.5), np.log(V + 0.5), n_log)
        du = u[1] - u[0]
        w = np.exp(u) * du
        w[0] *= 0.5; w[-1] *= 0.5
        xs.append(u - np.log(K)); ws.append(w)
    g = (np.concatenate(xs), np.concatenate(ws))
    _GRID_CACHE[key] = g
    return g


def bounds(top, V):
    """Vectorised exact bounds. top: (N, K) sorted descending."""
    K = top.shape[1]
    pK = top[:, -1]
    q = np.clip(1.0 - top.sum(1), 0.0, None)
    Htop = -(top * np.log(top)).sum(1)
    m = np.floor(q / pK)
    r = np.clip(q - m * pK, 0.0, None)
    rl = np.where(r > 1e-300, r * np.log(np.maximum(r, 1e-300)), 0.0)
    Hmin = Htop - m * pK * np.log(pK) - rl
    Hmax = Htop - q * np.log(np.maximum(q, 1e-300) / (V - K))
    Hmax = np.where(q > 1e-12, Hmax, Htop)
    Hmin = np.where(q > 1e-12, Hmin, Htop)
    return Htop, q, pK, Hmin, Hmax


def _tail_terms(gamma, c, x, w):
    """Return S = sum w e^{-g x - c x^2/2} and L = sum w e^{...} * (g x + c x^2/2), per token."""
    e = -np.outer(gamma, x) - 0.5 * np.outer(c, x * x)
    f = np.exp(e) * w
    return f.sum(1), -(f * e).sum(1)


def h_curved(top, V, c, iters=60, chunk=1024):
    """Entropy estimate with the curved tail. c: scalar or per-token array."""
    top = np.asarray(top, dtype=np.float64)
    N, K = top.shape
    Htop, q, pK, Hmin, Hmax = bounds(top, V)
    x, w = _grid(K, V)
    c = np.broadcast_to(np.asarray(c, dtype=np.float64), (N,)).copy()
    out = Hmin.copy()
    act = np.where(q > 1e-12)[0]
    for s in range(0, len(act), chunk):
        idx = act[s:s + chunk]
        target = q[idx] / pK[idx]
        ci = c[idx]
        # feasibility at gamma=0: lower c where the curved tail cannot hold enough mass
        S0, _ = _tail_terms(np.zeros(len(idx)), ci, x, w)
        bad = S0 < target
        if bad.any():
            lo, hi = np.zeros(bad.sum()), ci[bad].copy()
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                Sm, _ = _tail_terms(np.zeros(len(mid)), mid, x, w)
                ok = Sm >= target[bad]
                lo = np.where(ok, mid, lo); hi = np.where(ok, hi, mid)
            ci[bad] = lo
        lo, hi = np.zeros(len(idx)), np.full(len(idx), 60.0)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            Sm, _ = _tail_terms(mid, ci, x, w)
            big = Sm > target  # too much mass: steepen
            lo = np.where(big, mid, lo); hi = np.where(big, hi, mid)
        g = 0.5 * (lo + hi)
        S, L = _tail_terms(g, ci, x, w)
        # tail entropy: -sum p ln p with p = pK * f, ln p = ln pK + e
        Htail = pK[idx] * (-S * np.log(pK[idx]) + L)
        out[idx] = Htop[idx] + Htail
    return np.clip(out, Hmin, Hmax)


_LUT = {}


def _lut(K, V, c, n=600):
    """For fixed (K, V, c) the solved gamma depends only on t = q / p_(K), so tabulate L(t) once."""
    key = (K, V, round(float(c), 6), n)
    if key not in _LUT:
        tmax = float(V - K)
        lt = np.linspace(np.log(1e-6), np.log(tmax * (1 - 1e-9)), n)
        t = np.exp(lt)
        top_dummy = None
        # reuse the bisection with pK = 1 scale: solve gamma for target t
        x, w = _grid(K, V)
        ci = np.full(n, float(c))
        S0, _ = _tail_terms(np.zeros(n), ci, x, w)
        bad = S0 < t
        if bad.any():
            lo, hi = np.zeros(bad.sum()), ci[bad].copy()
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                Sm, _ = _tail_terms(np.zeros(len(mid)), mid, x, w)
                ok = Sm >= t[bad]
                lo = np.where(ok, mid, lo); hi = np.where(ok, hi, mid)
            ci[bad] = lo
        lo, hi = np.zeros(n), np.full(n, 60.0)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            Sm, _ = _tail_terms(mid, ci, x, w)
            big = Sm > t
            lo = np.where(big, mid, lo); hi = np.where(big, hi, mid)
        S, L = _tail_terms(0.5 * (lo + hi), ci, x, w)
        _LUT[key] = (lt, L)
    return _LUT[key]


def h_curved_fast(top, V, c):
    """Same estimator as h_curved (scalar c) via a lookup table: O(1) per token after the table."""
    top = np.asarray(top, dtype=np.float64)
    K = top.shape[1]
    Htop, q, pK, Hmin, Hmax = bounds(top, V)
    lt, Ltab = _lut(K, V, c)
    t = np.where(q > 1e-12, q / pK, 1e-6)
    L = np.interp(np.log(np.clip(t, np.exp(lt[0]), np.exp(lt[-1]))), lt, Ltab)
    H = Htop + q * (-np.log(pK)) + pK * L
    H = np.where(q > 1e-12, H, Htop)
    return np.clip(H, Hmin, Hmax)
