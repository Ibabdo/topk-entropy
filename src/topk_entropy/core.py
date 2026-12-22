"""Full-vocabulary entropy from top-K token probabilities.

Notation (per token): p_(1) >= ... >= p_(K) > 0 are the observed top-K probabilities,
q = 1 - sum_i p_(i) is the unseen mass, t = q / p_(K), V is the vocabulary size.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple, Union

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtri

ArrayLike = Union[np.ndarray, list, tuple]

Q_EPS = 1e-12  # unseen mass at or below this is treated as zero (float rounding)

__all__ = ["from_logprobs", "schur_bounds", "h_gauss", "estimate", "TopKEntropy"]


# ---------------------------------------------------------------------------
# input handling
# ---------------------------------------------------------------------------

def from_logprobs(logp_top: ArrayLike) -> np.ndarray:
    """Convert top-K log-probabilities (natural log, as returned by OpenAI/vLLM/Ollama) to probabilities.

    -inf entries (missing alternatives) become 0 and are ignored downstream.
    """
    lp = np.asarray(logp_top, dtype=np.float64)
    return np.exp(lp)


def _prepare(p_top: ArrayLike, vocab_size: int, from_logprobs_: bool) -> Tuple[np.ndarray, bool]:
    p = np.asarray(p_top, dtype=np.float64)
    if from_logprobs_:
        p = np.exp(p)
    single = p.ndim == 1
    if single:
        p = p[None, :]
    if p.ndim != 2:
        raise ValueError("p_top must be 1D (K,) or 2D (N, K)")
    if p.shape[1] == 0:
        raise ValueError("p_top must contain at least one probability")
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("probabilities must be finite and non-negative")
    if int(vocab_size) < 1:
        raise ValueError("vocab_size must be >= 1")
    p = -np.sort(-p, axis=1)  # descending; zero padding moves to the end
    k_eff = (p > 0).sum(1)
    if np.any(k_eff == 0):
        raise ValueError("each row needs at least one positive probability")
    if np.any(k_eff > vocab_size):
        raise ValueError("more positive probabilities than vocab_size")
    return p, single


def _basic(p: np.ndarray, vocab_size: int):
    """H_top, q, p_K, K_eff and the exact Schur bounds, vectorised over rows."""
    k_eff = (p > 0).sum(1)
    rows = np.arange(p.shape[0])
    pK = p[rows, k_eff - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)
    H_top = -plogp.sum(1)
    q = 1.0 - p.sum(1)
    # no unseen tokens left, or rounding noise: nothing to add
    q = np.where((q <= Q_EPS) | (k_eff >= vocab_size), 0.0, q)
    n_unseen = vocab_size - k_eff
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(q > 0, q / pK, 0.0)
        # H_min: fill unseen slots at height p_K, remainder r in one slot (most concentrated feasible tail)
        m = np.floor(t)
        r = np.clip(q - m * pK, 0.0, None)
        rl = np.where(r > 1e-300, r * np.log(np.where(r > 1e-300, r, 1.0)), 0.0)
        H_min = H_top - m * pK * np.log(pK) - rl
        # H_max: unseen mass spread uniformly (feasible since q / (V-K) <= p_K whenever t <= V-K)
        H_max = H_top - q * np.log(np.where(q > 0, q, 1.0) / np.maximum(n_unseen, 1))
    H_min = np.where(q > 0, H_min, H_top)
    H_max = np.where(q > 0, H_max, H_top)
    # inconsistent input (t > V-K: more unseen mass than V-K tokens of height p_K can hold)
    H_min = np.minimum(H_min, H_max)
    return H_top, q, pK, k_eff, t, H_min, H_max


# ---------------------------------------------------------------------------
# Schur bounds
# ---------------------------------------------------------------------------

def schur_bounds(p_top: ArrayLike, vocab_size: int, from_logprobs: bool = False):
    """Exact bounds on full-vocabulary Shannon entropy (nats) given the top-K probabilities.

    Every unseen token has 0 <= p_j <= p_(K) and the unseen tokens sum to q, so by Schur-concavity
    H_min <= H(p) <= H_max for every distribution consistent with the observation.

    Returns (H_top, H_min, H_max, q_tilde): floats for a 1D input, arrays of shape (N,) for (N, K).
    """
    p, single = _prepare(p_top, vocab_size, from_logprobs)
    H_top, q, _, _, _, H_min, H_max = _basic(p, int(vocab_size))
    out = (H_top, H_min, H_max, q)
    return tuple(float(x[0]) for x in out) if single else out


# ---------------------------------------------------------------------------
# Gaussian-logit tail
# ---------------------------------------------------------------------------

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_GRID: Dict[Tuple[int, int, int], tuple] = {}
_TABLE: Dict[Tuple[int, int], tuple] = {}
_M_EXTRA = 200


def _grid(K: int, V: int):
    key = (K, V, _M_EXTRA)
    if key not in _GRID:
        M = min(V, K + _M_EXTRA)
        zK = float(ndtri(1.0 - K / (V + 1.0)))
        zd = ndtri(1.0 - np.arange(K + 1, M + 1, dtype=np.float64) / (V + 1.0)) - zK
        has_cont = M < V
        zM = float(ndtri(1.0 - (M + 0.5) / (V + 1.0))) if has_cont else -np.inf
        _GRID[key] = (zK, zd, has_cont, zM)
    return _GRID[key]


def _S_of_sig(sig: float, K: int, V: int) -> float:
    """sum_{r=K+1}^{V} exp(sig * (z_r - z_K)): exact head, Gaussian-integral continuation."""
    zK, zd, has_cont, zM = _grid(K, V)
    s = float(np.sum(np.exp(sig * zd)))
    if has_cont:
        log_c = math.log(V + 1.0) + 0.5 * sig * sig - sig * zK + float(log_ndtr(zM - sig))
        s += math.exp(log_c) if log_c > -700.0 else 0.0
    return s


def _sigma_for_t(t: float, K: int, V: int) -> float:
    """Mass-matched logit scale: S(sigma) = t. Returns inf if t is below what sigma<=1000 reaches."""
    hi = 1.0
    while _S_of_sig(hi, K, V) > t and hi < 1000.0:
        hi *= 2.0
    if _S_of_sig(hi, K, V) > t:
        return math.inf
    return brentq(lambda s: _S_of_sig(s, K, V) - t, 0.0, hi, xtol=1e-10, rtol=1e-12)


def _G_of_sigma(sig: float, K: int, V: int) -> float:
    """G = sigma * sum_r w_r (z_r - z_K), so that H_tail = -q ln p_K - p_K * G."""
    zK, zd, has_cont, zM = _grid(K, V)
    w = np.exp(sig * zd)
    Ez = float(np.sum(w * zd))
    if has_cont:
        u = zM - sig
        log_fac = math.log(V + 1.0) + 0.5 * sig * sig - sig * zK
        t1 = log_fac + float(log_ndtr(u))
        t2 = log_fac - _LOG_SQRT_2PI - 0.5 * u * u
        if t1 > -700.0:
            c_mass = math.exp(t1)
            if u < -25.0:
                inv_u2 = 1.0 / (u * u)
                diff = math.exp(t2) * inv_u2 * (1.0 - 3.0 * inv_u2 + 15.0 * inv_u2 * inv_u2)
                Ez += c_mass * (zM - zK) - diff
            else:
                Ez += c_mass * (sig - zK) - (math.exp(t2) if t2 > -700.0 else 0.0)
    return sig * Ez


def _gauss_exact_row(Htop, q, pK, K, V, Hmin, Hmax) -> float:
    if q <= 0:
        return Htop
    t = q / pK
    if t >= (V - K) * (1.0 - 1e-12):
        return Hmax
    sig = _sigma_for_t(t, K, V)
    if not math.isfinite(sig):
        return Hmin
    H = Htop - q * math.log(pK) - pK * _G_of_sigma(sig, K, V)
    return min(max(H, Hmin), Hmax)


_T_LO = 1e-4  # below this, rows use the exact solver (rare: unseen mass far below p_K)
_N_NODES = 1500


def _table(K: int, V: int):
    """Cached interpolant of G(log t) on log-spaced t in [_T_LO, (V-K)(1-1e-9)]."""
    key = (K, V)
    if key not in _TABLE:
        t_hi = (V - K) * (1.0 - 1e-9)
        lt = np.linspace(math.log(_T_LO), math.log(t_hi), _N_NODES)
        # denser nodes near the top end, where sigma -> 0 and G changes fastest in log t
        lt = np.unique(np.concatenate([lt, math.log(t_hi) - np.geomspace(1e-9, 1.0, 120)]))
        lt = lt[lt <= math.log(t_hi)]
        G = np.empty_like(lt)
        ok = np.ones_like(lt, dtype=bool)
        for i, x in enumerate(lt):
            sig = _sigma_for_t(math.exp(x), K, V)
            if math.isfinite(sig):
                G[i] = _G_of_sigma(sig, K, V)
            else:
                ok[i] = False
        _TABLE[key] = (lt[ok], PchipInterpolator(lt[ok], G[ok], extrapolate=False))
    return _TABLE[key]


def _h_gauss_core(p, vocab_size, exact):
    V = int(vocab_size)
    H_top, q, pK, k_eff, t, H_min, H_max = _basic(p, V)
    H = H_top.copy()
    act = q > 0
    if exact:
        for i in np.where(act)[0]:
            H[i] = _gauss_exact_row(H_top[i], q[i], pK[i], int(k_eff[i]), V, H_min[i], H_max[i])
        return H, H_top, q, H_min, H_max
    for K in np.unique(k_eff[act]):
        rows = np.where(act & (k_eff == K))[0]
        K = int(K)
        lt, f = _table(K, V)
        x = np.log(t[rows])
        top_end = t[rows] >= (V - K) * (1.0 - 1e-12)
        inside = (x >= lt[0]) & (x <= lt[-1]) & ~top_end
        r_in = rows[inside]
        if len(r_in):
            G = f(np.log(t[r_in]))
            H[r_in] = H_top[r_in] - q[r_in] * np.log(pK[r_in]) - pK[r_in] * G
        H[rows[top_end]] = H_max[rows[top_end]]
        for i in rows[~inside & ~top_end]:  # outside the table: exact solver
            H[i] = _gauss_exact_row(H_top[i], q[i], pK[i], K, V, H_min[i], H_max[i])
    H = np.clip(H, H_min, H_max)
    return H, H_top, q, H_min, H_max


def h_gauss(p_top: ArrayLike, vocab_size: int, exact: bool = False, from_logprobs: bool = False):
    """Point estimate of full-vocabulary entropy (nats) with a mass-matched Gaussian-logit tail.

    The unseen tokens' sorted logits are modelled as Gaussian order statistics,
    z_(r) = sigma * Phi^{-1}(1 - r/(V+1)), anchored at the K-th observed token; sigma is chosen so the
    unseen mass equals q exactly. No fitted constants. The result is clipped to [H_min, H_max].

    exact=False (default) uses a cached lookup table per (K, vocab_size) (first call per K and V
    builds it, ~0.1 s); exact=True solves for sigma per token with brentq.
    """
    p, single = _prepare(p_top, vocab_size, from_logprobs)
    H = _h_gauss_core(p, vocab_size, exact)[0]
    return float(H[0]) if single else H


# ---------------------------------------------------------------------------
# all-in-one
# ---------------------------------------------------------------------------

@dataclass
class TopKEntropy:
    """All estimates in nats; D1_* are the perplexity equivalents exp(H)."""
    H_top: Union[float, np.ndarray]
    H_min: Union[float, np.ndarray]
    H_max: Union[float, np.ndarray]
    H_gauss: Union[float, np.ndarray]
    q_tilde: Union[float, np.ndarray]

    @property
    def D1_min(self):
        return np.exp(self.H_min)

    @property
    def D1_max(self):
        return np.exp(self.H_max)

    @property
    def D1_gauss(self):
        return np.exp(self.H_gauss)

    @property
    def width(self):
        return self.H_max - self.H_min

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ["H_top", "H_min", "H_max", "H_gauss", "q_tilde"]}
        d.update(D1_min=self.D1_min, D1_max=self.D1_max, D1_gauss=self.D1_gauss)
        return d


def estimate(p_top: ArrayLike, vocab_size: int, exact: bool = False, from_logprobs: bool = False) -> TopKEntropy:
    """Bounds, Gaussian-tail point estimate and perplexity equivalents in one call."""
    p, single = _prepare(p_top, vocab_size, from_logprobs)
    H, H_top, q, H_min, H_max = _h_gauss_core(p, vocab_size, exact)
    vals = [H_top, H_min, H_max, H, q]
    if single:
        vals = [float(v[0]) for v in vals]
    return TopKEntropy(H_top=vals[0], H_min=vals[1], H_max=vals[2], H_gauss=vals[3], q_tilde=vals[4])
