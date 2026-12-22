
import math
import numpy as np
from scipy.optimize import brentq


def _zipf_sum_and_ent(gamma: float, K: int, V: int, pK: float, exact_n: int = 64):
    """Fast sum S = sum_{j=K+1}^V (j/K)^{-gamma} and tail entropy using exact head + Euler-Maclaurin."""
    M = min(V, K + exact_n)
    j_ex = np.arange(K + 1, M + 1, dtype=np.float64)
    r_ex = j_ex / float(K)
    w_ex = r_ex ** (-gamma)
    S = float(np.sum(w_ex))
    # sum w_j * ln(r_j) for entropy
    L = float(np.sum(w_ex * np.log(r_ex)))

    if M < V:
        a = M + 0.5
        b = V + 0.5
        if abs(gamma - 1.0) < 1e-7:
            S_int = K * (math.log(b) - math.log(a))
            L_int = 0.5 * K * (math.log(b / K) ** 2 - math.log(a / K) ** 2)
        else:
            om = 1.0 - gamma
            ra, rb = a / K, b / K
            S_int = K * (rb ** om - ra ** om) / om
            L_int = K * ((rb ** om) * (om * math.log(rb) - 1.0) - (ra ** om) * (om * math.log(ra) - 1.0)) / (om * om)
        S += S_int
        L += L_int

    # Tail entropy = -sum p_j ln(p_j) = -pK * S * ln(pK) + gamma * pK * L
    H_tail = -pK * S * math.log(pK) + gamma * pK * L
    return pK * S, H_tail


def reconstruct_topk_entropy(top_probs: np.ndarray, vocab_size: int) -> dict:
    """Reconstruct full-vocabulary entropy H and bounds [H_min, H_max] from top-K probabilities.

    Args:
        top_probs: 1D array of top-K token probabilities (sorted descending, sum <= 1).
        vocab_size: Total vocabulary size V > K.
    """
    p = np.asarray(top_probs, dtype=np.float64)
    p = np.sort(p[p > 0.0])[::-1]
    K = len(p)
    if K == 0 or vocab_size <= K:
        raise ValueError("Need 1 <= K < vocab_size")

    s_top = float(np.sum(p))
    q_tilde = max(0.0, 1.0 - s_top)
    H_top = float(-np.sum(p * np.log(p)))
    p_norm = p / s_top
    TE_K = float(-np.sum(p_norm * np.log(p_norm)))

    if q_tilde <= 1e-12:
        return {
            "H_top": H_top, "TE_K": TE_K, "H_min": H_top, "H_max": H_top,
            "H_geom": H_top, "H_zipf": H_top, "q_tilde": 0.0, "width": 0.0,
        }

    pK = float(p[-1])
    # 1. Exact Schur-majorization bounds [H_min, H_max]
    m = int(math.floor(q_tilde / pK))
    r = max(0.0, q_tilde - m * pK)
    H_min = H_top - m * pK * math.log(pK) - (r * math.log(r) if r > 1e-300 else 0.0)
    H_max = H_top - q_tilde * math.log(q_tilde / float(vocab_size - K))

    # 2. Zero-parameter geometric tail (clamped to [H_min, H_max])
    t = q_tilde / pK
    H_geom = H_top - q_tilde * math.log(pK) + pK * ((t + 1.0) * math.log(t + 1.0) - t * math.log(t))
    H_geom = float(np.clip(H_geom, H_min, H_max))

    # 3. Mass-matched finite-V Zipf tail
    max_zipf_mass = (vocab_size - K) * pK
    if q_tilde >= max_zipf_mass * (1.0 - 1e-12):
        H_zipf = H_max
    else:
        lo, hi = 0.0, 2.0
        while _zipf_sum_and_ent(hi, K, vocab_size, pK)[0] > q_tilde and hi < 200.0:
            hi *= 2.0
        if _zipf_sum_and_ent(hi, K, vocab_size, pK)[0] > q_tilde:
            H_zipf = H_min
        else:
            gamma_star = brentq(
                lambda g: _zipf_sum_and_ent(g, K, vocab_size, pK)[0] - q_tilde,
                lo, hi, xtol=1e-6, rtol=1e-6
            )
            _, H_tail = _zipf_sum_and_ent(gamma_star, K, vocab_size, pK)
            H_zipf = float(np.clip(H_top + H_tail, H_min, H_max))

    return {
        "H_top": H_top,
        "TE_K": TE_K,
        "H_min": H_min,
        "H_max": H_max,
        "H_geom": H_geom,
        "H_zipf": H_zipf,
        "q_tilde": q_tilde,
        "width": H_max - H_min,
    }
