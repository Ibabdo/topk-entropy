# topk-entropy

Full-vocabulary entropy and perplexity from the **top-K token log-probabilities** that LLM APIs and inference servers return.

When the model is uncertain, most of its probability can sit outside the top 5–20 tokens. Raw top-K entropy then *falls* as true entropy rises, and renormalised top-K entropy (`TE@K`) is capped at ln K. Both badly understate exactly the tokens that uncertainty-based triggers and monitors care about. This package gives:

- **`schur_bounds`**: exact, assumption-free bounds `[H_min, H_max]` on the true entropy. They hold for every distribution consistent with the observed top-K. They follow from Schur-concavity and extend known entropy bounds given a single ranked abundance (Aw & Rosenberg 2018; Morrison & Rosenberg 2023) to a jointly observed top-K. `H_min` is never below `TE@K` or the common "residual mass as one extra token" correction, so it is never the looser lower bound.
- **`h_gauss`**: a point estimate with no fitted constants. It models the unseen logits as a Gaussian bulk and matches the unseen mass exactly. It takes about 0.5 µs per token, vectorised.

Pure NumPy and SciPy, Python ≥ 3.9, MIT licence.

```bash
pip install topk-entropy        # or: pip install .  from this folder
```

## Which one to use

| Job | Use |
|---|---|
| Rank tokens or answers by uncertainty, entropy-spike triggers, error detection AUROC | `H_min`, or the bounds. Almost all of the gain over `TE@K` comes from this. |
| Calibrated nats or perplexity, dashboards, a threshold set offline in true nats and applied where only top-K logprobs exist | `H_gauss`, reported with `[H_min, H_max]` |

### The bounds in 15 lines (no dependency needed)

```python
import numpy as np

def topk_entropy_bounds(p_top, V):
    """Exact bounds on full-vocab entropy (nats) from the top-K probabilities p_top."""
    p = np.sort(np.asarray(p_top, float))[::-1]
    p = p[p > 0]
    K, pK = len(p), p[-1]
    H_top = -(p * np.log(p)).sum()
    q = 1.0 - p.sum()                       # unseen mass
    if q <= 1e-12 or K >= V:
        return H_top, H_top
    m = np.floor(q / pK); r = q - m * pK    # most concentrated tail: slots at height p_K
    H_min = H_top - m * pK * np.log(pK) - (r * np.log(r) if r > 0 else 0.0)
    H_max = H_top - q * np.log(q / (V - K)) # flattest tail: uniform over V-K tokens
    return H_min, H_max
```

### Package API

```python
import topk_entropy as te

# probabilities, or natural-log logprobs straight from an API (from_logprobs=True)
logp = [-0.69, -1.90, -2.81, -3.51, -3.91]            # top-5 logprobs for one token
e = te.estimate(logp, vocab_size=151936, from_logprobs=True)
e.H_min, e.H_gauss, e.H_max, e.q_tilde                # nats
e.D1_min, e.D1_gauss, e.D1_max                        # perplexity equivalents exp(H)

H_top, H_min, H_max, q = te.schur_bounds(P, vocab_size)  # P: (N, K) batch -> arrays (N,)
H = te.h_gauss(P, vocab_size)                         # lookup table (default)
H_ref = te.h_gauss(P, vocab_size, exact=True)         # per-token brentq reference solver
```

Inputs may be unsorted, zero-padded (or padded with `-inf` logprobs), 1D for one token or 2D `(N, K)` for a batch. A top-K mass above 1 from float rounding is treated as zero unseen mass. `vocab_size` should be the size of the model's softmax (the logit dimension).

`topk_entropy.compare` has the baselines used in the evaluation (`te_at_k` and `h_zipf`, a single-exponent Zipf tail). They are kept for reproduction, not recommended.

## How `H_gauss` works

The unseen tokens' sorted logits are modelled as Gaussian order statistics, z₍ᵣ₎ = σ·Φ⁻¹(1 − r/(V+1)), anchored at the K-th observed token. The scale σ is solved so the unseen tokens carry exactly the observed missing mass q. That makes the tail's log-log slope steepen with rank, as it does in real models; a single Zipf exponent does not. For fixed (K, V), σ depends only on t = q / p₍K₎. The default mode tabulates the solution once per (K, V) (about 0.1 s) and interpolates. That stays within 2×10⁻⁵ nats of the exact solver over t ∈ [10⁻⁴, 0.99(V−K)]. The result is always clipped to `[H_min, H_max]`.

## Evidence

The evaluation compared the estimators to exact full-softmax entropy. Full details, scripts and data are in the accompanying `RESULTS.md`.

**Uncertain tokens (unseen mass ≥ 0.15), MAE in nats, K = 5 / 20.** Open-ended and factual prompts, T ∈ {0.7, 1.0, 1.2}.

| Model (V) | TE@K | Zipf tail | H_gauss (bias) |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct (152k) | 2.05 / 1.98 | 0.45 / 0.33 | 0.19 (+0.07) / 0.12 (+0.03) |
| SmolLM2-1.7B-Instruct (49k) | 2.19 / 2.08 | 0.37 / 0.23 | 0.20 (−0.02) / 0.11 (−0.05) |
| OLMo-2-1B-Instruct (100k) | 2.55 / 2.47 | 0.42 / 0.31 | 0.27 (−0.09) / 0.18 (−0.07) |
| Qwen2.5-1.5B base (152k) | 4.88 / 4.29 | 0.68 / 0.51 | 0.41 (−0.26) / 0.24 (−0.18) |
| Qwen2.5-3B-Instruct, real GSM8K + TriviaQA | 1.34 / 1.39 | 0.28 / 0.19 | 0.17 (+0.11) / 0.08 (+0.04) |
| Qwen2.5-7B-Instruct **4-bit** (152k), same questions | 2.29 / 2.28 | 0.31 / 0.17 | 0.31 (−0.20) / 0.17 (−0.17) |
| Qwen2.5-1.5B-Instruct **4-bit** (152k), same questions | 1.67 / 1.73 | 0.35 / 0.29 | 0.19 (+0.07) / 0.11 (+0.06) |

On 1B–3B models `H_gauss` beat the Zipf tail by 1.6–2.8×. **On the 4-bit 7B model it only tied Zipf** (every question-level 95% CI on the difference includes zero) and was biased low by about 0.2 nats. The 4-bit 1.5B control still beat Zipf, so quantization alone does not explain it at 1.5B, but size and quantization were not separated at 7B. Against `TE@K`, `H_gauss` was 8–19× more accurate at every size.

`[H_min, H_max]` contained the true entropy for 100% of 43,212 tokens at every K, on six models from 1B to 7B (vocabularies 49k to 152k).

**Wrong-answer detection AUROC.** 40 GSM8K + 250 TriviaQA questions, sampled at T = 1.0. Each answer is scored by its maximum token entropy, K = 5.

| Model | TE@K | H_min | H_gauss | exact entropy |
|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 0.647 | 0.735 | 0.740 | 0.742 |
| Qwen2.5-1.5B-Instruct | 0.747 | 0.843 | 0.846 | 0.844 |
| Qwen2.5-7B-Instruct 4-bit | 0.766 | 0.825 | 0.832 | 0.833 |

`H_gauss` is within ±0.003 AUROC of exact entropy in every setting tested, and `H_min` is within 0.008 of `H_gauss`. With max-token scoring the gain over `TE@K` held at 7B (+0.066, +0.031, +0.016 at K = 5, 10, 20). **With mean scoring there was no measurable gain at 7B** (−0.001 to +0.009, all CIs include zero), and only +0.007 to +0.011 at K = 20 on the smaller models.

**A fixed threshold in nats.** A threshold set on one model's exact entropy was applied to the other model's estimates. `H_gauss` reproduced the exact-entropy flag decisions with F1 0.71–1.00, including transfers to and from the 4-bit 7B (0.86–1.00). `TE@K` almost never fires above ln K (F1 at most 0.70, usually 0.00), and `H_min` under-flags (F1 0.00–0.95).

> **Scope and limitations**
> - Tested on open models from 1B to 7B (Qwen2.5, SmolLM2, OLMo-2). The only 7B was Qwen2.5-7B-Instruct in 4-bit, with one sampling seed. No unquantized 7B, no larger or frontier models.
> - `H_gauss` is not a universally better tail than Zipf: it won at 1B–3B and tied on the 7B. The fitted recalibration it was compared to was only scored on the 1B–2B suite.
> - Little effect where the model is sharp: on instruct models at T = 0.7, 44–72% of tokens have unseen mass < 0.01, and every estimator is accurate there.
> - `H_gauss` underestimates the flatter tails of the base model by about 0.18–0.26 nats on uncertain tokens.
> - Even when logits really are Gaussian, `H_gauss` is not exact (about 0.05–0.17 nats MAE in simulation), because the observed top-K are noisy order statistics.
> - `H_gauss` makes a threshold mean what it would with full logits. It does **not** make thresholds model-independent: exact-entropy thresholds themselves shift between models.
> - The bounds are guaranteed only if the reported top-K really are the K most likely tokens of the distribution you care about (same temperature, no hidden filtering).

## AI use

This work was done with substantial help from AI assistants (Anthropic's Claude and Google's Gemini), at the author's direction. They did much of the derivation, code, experiments and drafting. The author chose the questions and directed the work, and is responsible for the content. The package code and tests were written by Claude.

## Reproducing the evaluation

`evaluation/` contains the scripts behind every number above and in the technical note, with a step-by-step table in `evaluation/README.md`. The full results write-up is `evaluation/RESULTS.md`.

## Citing

If you use this package, please cite the technical note (see `CITATION.cff`):

> I. Abdo. *Recovering Full-Vocabulary Entropy from Top-K LLM Log-Probabilities: Exact Schur Bounds and a Gaussian-Logit Tail.* Technical note, Zenodo, 2026. [doi:10.5281/zenodo.25516454](https://doi.org/10.5281/zenodo.25516454)

For the bounds, please also cite the prior work they extend: A. Aw and N. A. Rosenberg, *J. Math. Biol.* 77 (2018); M. L. Morrison and N. A. Rosenberg, *J. Math. Biol.* 87 (2023).

## Tests

```bash
pip install ".[test]" && pytest
```
