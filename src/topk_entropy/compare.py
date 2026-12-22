"""Comparison estimators used in the validation write-up. Not recommended for new use.

- te_at_k: renormalised top-K entropy (capped at ln K).
- h_zipf: single-exponent mass-matched Zipf tail (biased upward by ~0.2-0.6 nats on real LLM tails).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from .core import _basic, _prepare

__all__ = ["te_at_k", "h_zipf"]


def te_at_k(p_top, from_logprobs: bool = False):
    p = np.asarray(p_top, dtype=np.float64)
    if from_logprobs:
        p = np.exp(p)
    single = p.ndim == 1
    p = np.atleast_2d(p)
    s = p.sum(1, keepdims=True)
    pn = np.where(p > 0, p / s, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.where(pn > 0, pn * np.log(np.where(pn > 0, pn, 1.0)), 0.0).sum(1)
    return float(H[0]) if single else H


def _zipf_sum_and_ent(gamma, K, V, pK, exact_n=64):
    M = min(V, K + exact_n)
    r_ex = np.arange(K + 1, M + 1, dtype=np.float64) / float(K)
    w_ex = r_ex ** (-gamma)
    S = float(np.sum(w_ex))
    L = float(np.sum(w_ex * np.log(r_ex)))
    if M < V:
        a, b = M + 0.5, V + 0.5
        if abs(gamma - 1.0) < 1e-7:
            S += K * (math.log(b) - math.log(a))
            L += 0.5 * K * (math.log(b / K) ** 2 - math.log(a / K) ** 2)
        else:
            om = 1.0 - gamma
            ra, rb = a / K, b / K
            S += K * (rb ** om - ra ** om) / om
            L += K * ((rb ** om) * (om * math.log(rb) - 1.0) - (ra ** om) * (om * math.log(ra) - 1.0)) / (om * om)
    return pK * S, -pK * S * math.log(pK) + gamma * pK * L


def h_zipf(p_top, vocab_size: int, from_logprobs: bool = False):
    p, single = _prepare(p_top, vocab_size, from_logprobs)
    V = int(vocab_size)
    H_top, q, pK, k_eff, t, H_min, H_max = _basic(p, V)
    H = H_top.copy()
    for i in np.where(q > 0)[0]:
        K = int(k_eff[i])
        if q[i] >= (V - K) * pK[i] * (1 - 1e-12):
            H[i] = H_max[i]
            continue
        hi = 2.0
        while _zipf_sum_and_ent(hi, K, V, pK[i])[0] > q[i] and hi < 200.0:
            hi *= 2.0
        if _zipf_sum_and_ent(hi, K, V, pK[i])[0] > q[i]:
            H[i] = H_min[i]
            continue
        g = brentq(lambda x: _zipf_sum_and_ent(x, K, V, pK[i])[0] - q[i], 0.0, hi, xtol=1e-8)
        H[i] = H_top[i] + _zipf_sum_and_ent(g, K, V, pK[i])[1]
    H = np.clip(H, H_min, H_max)
    return float(H[0]) if single else H
