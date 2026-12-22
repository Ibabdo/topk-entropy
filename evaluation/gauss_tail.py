import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtri, log_ndtr

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_GAUSS_CACHE = {}

def _get_gauss_grid(K: int, V: int, M_extra: int = 200):
    key = (K, V, M_extra)
    if key not in _GAUSS_CACHE:
        M = min(V, K + M_extra)
        zK = float(ndtri(1.0 - K / (V + 1.0)))
        zd = ndtri(1.0 - np.arange(K + 1, M + 1, dtype=np.float64) / (V + 1.0)) - zK
        has_cont = (M < V)
        zM = float(ndtri(1.0 - (M + 0.5) / (V + 1.0))) if has_cont else -np.inf
        _GAUSS_CACHE[key] = (zK, zd, has_cont, zM)
    return _GAUSS_CACHE[key]

def h_gauss_matched(p_top: np.ndarray, V: int) -> float:
    """Zero-parameter mass-matched finite-V Gaussian-logit tail entropy."""
    p_top = np.asarray(p_top, dtype=np.float64)
    K = len(p_top)
    pK = float(p_top[-1])
    H_top = float(-np.sum(p_top * np.log(np.maximum(p_top, 1e-300))))
    q = max(0.0, 1.0 - float(np.sum(p_top)))
    if q <= 1e-15 or pK <= 1e-300:
        return H_top
    m = int(math.floor(q / pK))
    r = max(0.0, q - m * pK)
    H_min = H_top - m * pK * math.log(pK) - (r * math.log(r) if r > 1e-300 else 0.0)
    H_max = H_top - q * math.log(q / float(V - K))
    t_target = q / pK
    if t_target >= V - K - 1e-9:
        return H_max

    zK, zd, has_cont, zM = _get_gauss_grid(K, V)
    log_Vp1 = math.log(V + 1.0)

    def S_of_sig(sig: float) -> float:
        s_d = float(np.sum(np.exp(sig * zd)))
        if not has_cont:
            return s_d
        log_c = log_Vp1 + 0.5 * sig * sig - sig * zK + float(log_ndtr(zM - sig))
        return s_d + (math.exp(log_c) if log_c > -700.0 else 0.0)

    hi = 1.0
    while S_of_sig(hi) > t_target and hi < 1000.0:
        hi *= 2.0
    if S_of_sig(hi) > t_target:
        return H_min
    sig = brentq(lambda s: S_of_sig(s) - t_target, 0.0, hi, xtol=1e-8, rtol=1e-8)

    w_d = np.exp(sig * zd)
    Ez = float(np.sum(w_d * zd))
    if has_cont:
        u = zM - sig
        log_fac = log_Vp1 + 0.5 * sig * sig - sig * zK
        log_Phi = float(log_ndtr(u))
        log_phi = -_LOG_SQRT_2PI - 0.5 * u * u
        t1 = log_fac + log_Phi
        t2 = log_fac + log_phi
        if t1 > -700.0:
            c_mass = math.exp(t1)
            if u < -25.0:
                inv_u2 = 1.0 / (u * u)
                diff_term = math.exp(t2) * inv_u2 * (1.0 - 3.0 * inv_u2 + 15.0 * inv_u2 * inv_u2)
                Ez += c_mass * (zM - zK) - diff_term
            else:
                Ez += c_mass * (sig - zK) - (math.exp(t2) if t2 > -700.0 else 0.0)

    H_tail = -q * math.log(pK) - pK * sig * Ez
    return min(max(H_top + H_tail, H_min), H_max)
