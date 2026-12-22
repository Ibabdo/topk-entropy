import math

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ndtri

import topk_entropy as te
from topk_entropy.compare import h_zipf, te_at_k

VOCABS = [49152, 100352, 151936]
KS = [5, 10, 20]


def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def row_with_t(K, t, frac=0.999):
    """Top-K row whose unseen mass is exactly t * p_K."""
    pK = frac / (K + t)
    head = np.full(K, pK)
    head[0] += 1.0 - t * pK - K * pK
    return head


def random_full_dists(V, n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        z = rng.standard_normal(V) * rng.uniform(1.0, 4.0)
        z[: rng.integers(1, 30)] += rng.uniform(0, 12)  # a few strong candidates
        z /= rng.choice([0.7, 1.0, 1.2])
        p = np.exp(z - z.max())
        out.append(p / p.sum())
    return out


# ---------------------------------------------------------------- bounds

@pytest.mark.parametrize("K", KS)
def test_sandwich_covers_true_entropy(K):
    V = 20000
    for p in random_full_dists(V, 40, seed=K):
        top = np.sort(p)[::-1][:K]
        H = entropy(p)
        H_top, H_min, H_max, q = te.schur_bounds(top, V)
        assert H_min - 1e-9 <= H <= H_max + 1e-9
        Hg = te.h_gauss(top, V)
        assert H_min - 1e-12 <= Hg <= H_max + 1e-12


def test_bounds_are_attained():
    V, K = 1000, 3
    top = np.array([0.4, 0.2, 0.1])
    q = 0.3
    _, H_min, H_max, qq = te.schur_bounds(top, V)
    assert qq == pytest.approx(q)
    # H_max: uniform tail; H_min: three slots at 0.1
    assert H_max == pytest.approx(entropy(np.concatenate([top, np.full(V - K, q / (V - K))])))
    assert H_min == pytest.approx(entropy(np.concatenate([top, [0.1, 0.1, 0.1]])))


def test_batch_matches_single():
    V = 151936
    rows = np.array([row_with_t(10, t) for t in [0.01, 1, 10, 1e3, 5e4]])
    batch = te.estimate(rows, V)
    for i, r in enumerate(rows):
        s = te.estimate(r, V)
        assert s.H_gauss == pytest.approx(batch.H_gauss[i], abs=1e-12)
        assert s.H_min == pytest.approx(batch.H_min[i], abs=1e-12)


# ---------------------------------------------------------------- input handling

def test_unsorted_input_is_sorted():
    V = 50000
    a = np.array([0.05, 0.3, 0.1, 0.15, 0.05])
    assert te.h_gauss(a, V) == pytest.approx(te.h_gauss(np.sort(a)[::-1], V))
    assert te.schur_bounds(a, V) == pytest.approx(te.schur_bounds(np.sort(a)[::-1], V))


def test_from_logprobs_flag_and_helper():
    V = 50000
    p = np.array([0.5, 0.2, 0.1, 0.05])
    lp = np.log(p)
    assert te.h_gauss(lp, V, from_logprobs=True) == pytest.approx(te.h_gauss(p, V))
    assert np.allclose(te.from_logprobs(lp), p)
    e1, e2 = te.estimate(lp, V, from_logprobs=True), te.estimate(p, V)
    assert e1.H_gauss == pytest.approx(e2.H_gauss) and e1.H_max == pytest.approx(e2.H_max)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mass_over_one_from_rounding(dtype):
    V = 1000
    p = np.array([0.7, 0.2, 0.1000001], dtype=dtype)  # sums slightly above 1
    e = te.estimate(p, V)
    assert e.q_tilde == 0.0
    assert e.H_top == e.H_min == e.H_max == e.H_gauss


def test_zero_padded_rows():
    V = 50000
    full = np.array([0.5, 0.2, 0.1, 0.05, 0.03])
    padded = np.array([[0.5, 0.2, 0.1, 0.05, 0.03, 0.0, 0.0], [0.4, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0]])
    out = te.estimate(padded, V)
    assert out.H_gauss[0] == pytest.approx(te.h_gauss(full, V))
    assert out.H_gauss[1] == pytest.approx(te.h_gauss([0.4, 0.3, 0.1], V))
    assert np.all(np.isfinite(out.H_min)) and np.all(out.H_min <= out.H_gauss + 1e-12)


def test_minus_inf_logprobs_are_padding():
    V = 50000
    lp = np.log([0.5, 0.2, 0.1])
    padded = np.concatenate([lp, [-np.inf, -np.inf]])
    assert te.h_gauss(padded, V, from_logprobs=True) == pytest.approx(te.h_gauss(lp, V, from_logprobs=True))


def test_K_equals_1():
    V = 32000
    for p1 in [0.99, 0.5, 0.05, 1e-3]:
        e = te.estimate([p1], V)
        assert e.H_min <= e.H_gauss <= e.H_max
        assert te.h_gauss([p1], V) == pytest.approx(te.h_gauss([p1], V, exact=True), abs=1e-4)


def test_K_equals_vocab_size():
    p = np.array([0.5, 0.3, 0.2])
    e = te.estimate(p, 3)
    assert e.q_tilde == 0.0 and e.H_gauss == pytest.approx(entropy(p)) == e.H_min == e.H_max


def test_invalid_inputs():
    with pytest.raises(ValueError):
        te.h_gauss([0.5, 0.3, 0.2, 0.1], 3)  # more tokens than vocab
    with pytest.raises(ValueError):
        te.h_gauss([0.0, 0.0], 100)
    with pytest.raises(ValueError):
        te.h_gauss([-0.1, 0.5], 100)
    with pytest.raises(ValueError):
        te.h_gauss([np.nan, 0.5], 100)
    with pytest.raises(ValueError):
        te.h_gauss(np.ones((2, 2, 2)) * 0.1, 100)


@pytest.mark.parametrize("V", VOCABS)
def test_extreme_t(V):
    K = 5
    # t -> 0: tail mass tiny; estimate collapses to H_top + O(q)
    r = row_with_t(K, 1e-9)
    e = te.estimate(r, V)
    assert e.H_gauss - e.H_top < 1e-6
    # t -> V-K: tail as flat as allowed; estimate -> H_max
    r = row_with_t(K, (V - K) * (1 - 1e-13), frac=1.0)
    e = te.estimate(r, V)
    assert e.H_gauss == pytest.approx(e.H_max, abs=1e-6)
    # t beyond V-K (inconsistent input) must not crash or invert the bounds
    pK = 1e-6
    top = np.full(K, pK)
    e = te.estimate(top, 1000)
    assert e.H_min <= e.H_gauss <= e.H_max


# ---------------------------------------------------------------- h_gauss accuracy

@pytest.mark.parametrize("V", VOCABS)
@pytest.mark.parametrize("K", KS)
def test_table_matches_exact(V, K):
    ts = np.exp(np.linspace(np.log(1e-4), np.log(0.99 * (V - K)), 400))
    rows = np.array([row_with_t(K, t) for t in ts])
    d = np.abs(te.h_gauss(rows, V) - te.h_gauss(rows, V, exact=True))
    assert d.max() < 1e-4


@pytest.mark.parametrize("K", [1, 5, 20])
def test_gauss_matches_explicit_sum_over_all_ranks(K):
    V = 151936
    j = np.arange(K + 1, V + 1)
    z = ndtri(1 - j / (V + 1)) - ndtri(1 - K / (V + 1))
    for t in [0.05, 2.0, 40.0, 3000.0]:
        p = row_with_t(K, t)
        pK, q = p[-1], 1 - p.sum()
        s = brentq(lambda x: (pK * np.exp(x * z)).sum() - q, 0, 500, xtol=1e-12)
        tail = pK * np.exp(s * z)
        H_ref = entropy(p) + entropy(tail)
        assert te.h_gauss(p, V, exact=True) == pytest.approx(H_ref, abs=1e-5)
        assert te.h_gauss(p, V) == pytest.approx(H_ref, abs=1e-4)


def test_gauss_on_gaussian_logit_distribution_is_accurate():
    """Exactly Gaussian logits: H_gauss is not exact (the sampled top-K are noisy order statistics),
    but it should be within a few tenths of a nat and far better than the single-exponent Zipf tail."""
    V = 100000
    rng = np.random.default_rng(1)
    eg, ez = [], []
    for _ in range(10):
        z = rng.standard_normal(V) * 2.5
        p = np.exp(z - z.max()); p /= p.sum()
        top = np.sort(p)[::-1][:10]
        eg.append(abs(te.h_gauss(top, V) - entropy(p)))
        ez.append(abs(h_zipf(top, V) - entropy(p)))
    assert np.mean(eg) < 0.25
    assert np.mean(eg) < 0.5 * np.mean(ez)


# ---------------------------------------------------------------- estimate / compare

def test_estimate_fields_and_perplexity():
    e = te.estimate([0.3, 0.15, 0.1, 0.05, 0.05], 128000)
    assert e.D1_gauss == pytest.approx(math.exp(e.H_gauss))
    assert e.D1_min <= e.D1_gauss <= e.D1_max
    assert e.width == pytest.approx(e.H_max - e.H_min)
    d = e.as_dict()
    assert set(d) >= {"H_top", "H_min", "H_max", "H_gauss", "q_tilde", "D1_min", "D1_max", "D1_gauss"}


def test_compare_estimators():
    V = 128000
    p = np.array([0.3, 0.15, 0.1, 0.05, 0.05])
    assert te_at_k(p) <= math.log(5) + 1e-12
    _, H_min, H_max, _ = te.schur_bounds(p, V)
    assert H_min <= h_zipf(p, V) <= H_max


def test_hmin_dominates_renormalised_and_bucket_bounds():
    """TE@K <= H_min, and the single-atom residual bound H_top - q ln q <= H_min, on random rows."""
    rng = np.random.default_rng(3)
    V = 100000
    for K in [1, 5, 20]:
        for _ in range(500):
            p = np.sort(rng.dirichlet(np.ones(K) * rng.uniform(0.1, 3)))[::-1] * rng.uniform(0.05, 1.0)
            H_top, H_min, H_max, q = te.schur_bounds(p, V)
            assert te_at_k(p) <= H_min + 1e-9
            if q > 0:
                assert H_top - q * math.log(q) <= H_min + 1e-9
