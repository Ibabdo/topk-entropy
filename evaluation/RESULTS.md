# Top-K entropy reconstruction on real LLM logits: results

20 Dec 2026. Tests the handover "Top-K Truncated-Logprob Entropy & Perplexity Reconstruction for LLMs" on real full-vocabulary softmax outputs. Estimator code is the handover's `topk_entropy.py`, used verbatim. ("The handover" is the original research brief that proposed the estimators; its reference code is `handover_reference.py`.)

## Verdict: Go on the handover's criteria, with two corrections to the story

**The Go bar is met on every model and every K.** On uncertain tokens (q̃ ≥ 0.15), `H_zipf` cuts MAE by 4.5x to 9.0x versus `TE@K` (bar: 2x). Spearman ρ on those tokens goes from 0.41–0.65 to 0.98–0.99. Top-10% uncertain-token detection F1 rises by +0.12 to +0.44, and every 95% bootstrap CI excludes zero. `[H_min, H_max]` covered the true entropy on 100.0% of 8,952 tokens × 3 K values.

**Correction 1: the detection and ranking gain is the bound's, not Zipf's.** `H_min` alone (a pure bound, no tail model) gets within ±0.02 F1 of `H_zipf` everywhere, and its Spearman ρ is the same to two decimals. Anyone who only needs "which tokens are uncertain" (EDEN-style branching triggers, Entropy Sentinel-style monitoring) gets nearly the whole win from adding the missing-mass term. The Zipf tail matters only for absolute values (calibrated nats, thresholds that carry across models, perplexity).

**Correction 2: Zipf-match is not the best absolute estimator on real tails.** It is biased upward by +0.2 to +0.6 nats on uncertain tokens on all four models. Real tails are not a single power law: the local slope is about 1.2–1.5 at ranks 20–1,000 and steepens to 1.8–2.7 past rank 10,000, so one mass-matched exponent puts too much mass deep in the vocabulary. A 6-coefficient linear recalibration of the zero-parameter outputs (`H_cal`, fitted leave-one-model-out on the other three models) roughly halves Zipf's error on the instruct models (for example 0.10 vs 0.23 nats MAE at K=20 on SmolLM2). On the base model the plain midpoint `H_mid` beats Zipf (0.39 vs 0.51 at K=20). `Geom` does not reproduce its synthetic K=5 win: on real logits it is barely better than `H_min` (it underestimates by about 0.9–2.6 nats on uncertain tokens).

**Failure regime, stated plainly:** at T=0.7, RLHF'd instruct models rarely produce uncertain tokens. Only 0.4–11% of tokens have q̃ ≥ 0.15 (0.4–1.8% at K=20), and 44–72% of all tokens have q̃ < 0.01, where every method including raw `H_top` is already accurate. The gains concentrate at T ≥ 1.0 and in base models (Qwen2.5 base: 54% of tokens have q̃ ≥ 0.15 at K=5).

**Recommendation:** ship `[H_min, H_max]` plus a tail point estimate as the replacement for `TE@K`. Don't present Zipf-match as calibrated. Next step if pursuing it: a two-regime tail (power law to about rank 1k, then a steeper slope), or a fixed bias term, checked on 7–8B models and real GSM8K/TriviaQA prompts.

## Setup

- Models (CPU, fp32, no GPU on this box): Qwen2.5-1.5B-Instruct (V=151,936), SmolLM2-1.7B-Instruct (V=49,152), OLMo-2-0425-1B-Instruct (V=100,352), and Qwen2.5-1.5B base as a non-RLHF contrast. Llama-3.2 and Gemma-2 are gated and could not be downloaded. 7–8B models were not run on this box (15 GB RAM, no GPU); a 4-bit Qwen2.5-7B was later run on a laptop, see `RESULTS_7B.md`.
- Prompts: 10 low-entropy (GSM8K-style arithmetic, trivia, MMLU-style multiple choice, translation) and 10 high-entropy (creative, brainstorming, ambiguous). These were written for this test, not drawn from the official datasets. Chat template for instruct models.
- Sampling at T ∈ {0.7, 1.0, 1.2}, up to 40 tokens per prompt, giving 2,138–2,311 tokens per model and 8,952 in total. At every step H_true is computed in float64 from the full softmax of logits/T over the full logit dimension. Then everything beyond K ∈ {5, 10, 20} is masked.
- V = full logit dimension, including padded ids. Detection F1: within each generation trace, the top 10% of tokens by estimator vs by H_true (equal set sizes, so P = R = F1); paired bootstrap over 60 traces per model.
- `H_cal` is an extra baseline not in the handover: least squares of H_true on [1, H_min, H_max, q̃, H_geom, H_zipf], trained on the other three models.

### Uncertain tokens (q̃ ≥ 0.15): MAE in nats (Spearman ρ)

| Model | K | n | TE_K | H_min | H_geom | H_mid | H_zipf | H_cal | TE/Zipf MAE ratio |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-I | 5 | 386 | 2.05 (0.43) | 0.98 (0.98) | 0.87 (0.97) | 0.85 (0.98) | 0.45 (0.98) | 0.28 (0.98) | 4.5x |
| Qwen2.5-1.5B-I | 10 | 267 | 2.05 (0.54) | 0.93 (0.98) | 0.87 (0.98) | 0.65 (0.99) | 0.37 (0.99) | 0.21 (0.99) | 5.6x |
| Qwen2.5-1.5B-I | 20 | 189 | 1.98 (0.59) | 0.84 (0.98) | 0.80 (0.98) | 0.52 (0.99) | 0.33 (0.99) | 0.16 (0.99) | 6.1x |
| SmolLM2-1.7B-I | 5 | 466 | 2.19 (0.41) | 1.08 (0.97) | 0.96 (0.97) | 0.61 (0.97) | 0.37 (0.98) | 0.21 (0.98) | 5.9x |
| SmolLM2-1.7B-I | 10 | 337 | 2.15 (0.50) | 1.00 (0.98) | 0.94 (0.98) | 0.41 (0.98) | 0.28 (0.99) | 0.13 (0.99) | 7.7x |
| SmolLM2-1.7B-I | 20 | 246 | 2.08 (0.61) | 0.90 (0.98) | 0.87 (0.98) | 0.27 (0.99) | 0.23 (0.99) | 0.10 (0.99) | 9.0x |
| OLMo-2-1B-I | 5 | 654 | 2.55 (0.46) | 1.31 (0.97) | 1.20 (0.97) | 0.61 (0.97) | 0.42 (0.98) | 0.27 (0.98) | 6.0x |
| OLMo-2-1B-I | 10 | 505 | 2.51 (0.56) | 1.21 (0.98) | 1.16 (0.98) | 0.42 (0.98) | 0.34 (0.99) | 0.20 (0.99) | 7.3x |
| OLMo-2-1B-I | 20 | 390 | 2.47 (0.65) | 1.11 (0.98) | 1.09 (0.98) | 0.30 (0.99) | 0.31 (0.99) | 0.16 (0.99) | 8.0x |
| Qwen2.5-1.5B base | 5 | 1253 | 4.88 (0.42) | 2.64 (0.98) | 2.56 (0.98) | 0.61 (0.97) | 0.68 (0.98) | 0.54 (0.98) | 7.2x |
| Qwen2.5-1.5B base | 10 | 1181 | 4.59 (0.50) | 2.37 (0.98) | 2.32 (0.98) | 0.49 (0.98) | 0.58 (0.99) | 0.42 (0.99) | 7.9x |
| Qwen2.5-1.5B base | 20 | 1114 | 4.29 (0.57) | 2.09 (0.99) | 2.07 (0.99) | 0.39 (0.99) | 0.51 (0.99) | 0.34 (0.99) | 8.5x |

### Bias on uncertain tokens (q̃ ≥ 0.15), nats

| Model | K | TE_K | H_min | H_geom | H_mid | H_zipf | H_cal |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-I | 5 | -2.05 | -0.98 | -0.87 | +0.85 | +0.40 | +0.22 |
| Qwen2.5-1.5B-I | 20 | -1.98 | -0.84 | -0.80 | +0.52 | +0.31 | +0.12 |
| SmolLM2-1.7B-I | 5 | -2.19 | -1.08 | -0.96 | +0.59 | +0.30 | +0.08 |
| SmolLM2-1.7B-I | 20 | -2.08 | -0.90 | -0.87 | +0.25 | +0.22 | -0.01 |
| OLMo-2-1B-I | 5 | -2.55 | -1.31 | -1.20 | +0.56 | +0.30 | -0.01 |
| OLMo-2-1B-I | 20 | -2.47 | -1.11 | -1.09 | +0.24 | +0.28 | +0.00 |
| Qwen2.5-1.5B base | 5 | -4.88 | -2.64 | -2.56 | +0.01 | +0.61 | -0.44 |
| Qwen2.5-1.5B base | 20 | -4.29 | -2.09 | -2.07 | -0.07 | +0.49 | -0.29 |

### All tokens: MAE / RMSE, nats

| Model | K | H_top | TE_K | H_min | H_geom | H_mid | H_zipf | H_cal |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-I | 5 | 0.51/1.15 | 0.46/1.01 | 0.21/0.50 | 0.18/0.45 | 0.20/0.40 | 0.09/0.28 | 0.07/0.17 |
| Qwen2.5-1.5B-I | 10 | 0.40/1.00 | 0.34/0.82 | 0.14/0.38 | 0.13/0.36 | 0.11/0.26 | 0.05/0.19 | 0.04/0.11 |
| Qwen2.5-1.5B-I | 20 | 0.31/0.85 | 0.25/0.66 | 0.10/0.28 | 0.09/0.27 | 0.07/0.18 | 0.03/0.13 | 0.02/0.07 |
| SmolLM2-1.7B-I | 5 | 0.63/1.33 | 0.57/1.17 | 0.26/0.60 | 0.23/0.55 | 0.17/0.33 | 0.09/0.24 | 0.06/0.13 |
| SmolLM2-1.7B-I | 10 | 0.50/1.18 | 0.43/0.97 | 0.18/0.46 | 0.17/0.44 | 0.09/0.19 | 0.05/0.16 | 0.03/0.08 |
| SmolLM2-1.7B-I | 20 | 0.40/1.03 | 0.32/0.80 | 0.13/0.36 | 0.12/0.35 | 0.05/0.11 | 0.03/0.11 | 0.02/0.05 |
| OLMo-2-1B-I | 5 | 0.93/1.84 | 0.85/1.62 | 0.42/0.85 | 0.37/0.80 | 0.22/0.39 | 0.13/0.34 | 0.09/0.20 |
| OLMo-2-1B-I | 10 | 0.79/1.68 | 0.67/1.38 | 0.31/0.68 | 0.29/0.66 | 0.12/0.24 | 0.08/0.25 | 0.05/0.14 |
| OLMo-2-1B-I | 20 | 0.67/1.53 | 0.54/1.18 | 0.23/0.54 | 0.22/0.53 | 0.07/0.16 | 0.06/0.20 | 0.04/0.11 |
| Qwen2.5-1.5B base | 5 | 3.05/4.48 | 2.71/3.94 | 1.46/2.16 | 1.41/2.11 | 0.35/0.55 | 0.37/0.62 | 0.30/0.49 |
| Qwen2.5-1.5B base | 10 | 2.89/4.33 | 2.42/3.58 | 1.23/1.87 | 1.21/1.85 | 0.26/0.43 | 0.30/0.51 | 0.22/0.37 |
| Qwen2.5-1.5B base | 20 | 2.72/4.16 | 2.15/3.23 | 1.03/1.60 | 1.02/1.59 | 0.20/0.33 | 0.25/0.42 | 0.17/0.30 |

### Top-10% uncertain-token detection F1 (per generation trace, P=R=F1)

| Model | K | H_top | TE_K | H_min | H_zipf | H_cal | Zipf − TE (95% CI) | Zipf − H_min |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-I | 5 | 0.48 | 0.69 | 0.95 | 0.94 | 0.94 | +0.26 [0.19, 0.33] | -0.004 |
| Qwen2.5-1.5B-I | 10 | 0.64 | 0.81 | 0.96 | 0.97 | 0.97 | +0.16 [0.10, 0.23] | +0.006 |
| Qwen2.5-1.5B-I | 20 | 0.72 | 0.86 | 0.97 | 0.98 | 0.99 | +0.12 [0.07, 0.17] | +0.010 |
| SmolLM2-1.7B-I | 5 | 0.41 | 0.65 | 0.93 | 0.94 | 0.94 | +0.29 [0.22, 0.36] | +0.017 |
| SmolLM2-1.7B-I | 10 | 0.57 | 0.73 | 0.96 | 0.97 | 0.98 | +0.25 [0.18, 0.32] | +0.012 |
| SmolLM2-1.7B-I | 20 | 0.68 | 0.79 | 0.96 | 0.99 | 0.98 | +0.20 [0.14, 0.27] | +0.029 |
| OLMo-2-1B-I | 5 | 0.34 | 0.64 | 0.92 | 0.93 | 0.93 | +0.29 [0.22, 0.36] | +0.011 |
| OLMo-2-1B-I | 10 | 0.45 | 0.73 | 0.93 | 0.93 | 0.94 | +0.20 [0.15, 0.26] | +0.008 |
| OLMo-2-1B-I | 20 | 0.57 | 0.81 | 0.95 | 0.96 | 0.97 | +0.15 [0.10, 0.20] | +0.013 |
| Qwen2.5-1.5B base | 5 | 0.21 | 0.40 | 0.84 | 0.84 | 0.84 | +0.44 [0.36, 0.51] | -0.001 |
| Qwen2.5-1.5B base | 10 | 0.25 | 0.45 | 0.88 | 0.87 | 0.86 | +0.42 [0.35, 0.50] | -0.004 |
| Qwen2.5-1.5B base | 20 | 0.29 | 0.55 | 0.86 | 0.88 | 0.88 | +0.34 [0.27, 0.41] | +0.021 |

### Coverage, width, and how often tokens are uncertain

| Model | V | tokens | mean H | K | coverage | mean width (all / q̃≥.15) | q̃<0.01 | q̃≥0.15 at T=0.7 / 1.0 / 1.2 |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-I | 151936 | 2138 | 1.03 | 5 | 100.0% | 0.81 / 3.66 | 58% | 5.2% / 18.9% / 30.6% |
| Qwen2.5-1.5B-I | 151936 | 2138 | 1.03 | 10 | 100.0% | 0.51 / 3.16 | 66% | 1.2% / 11.9% / 24.8% |
| Qwen2.5-1.5B-I | 151936 | 2138 | 1.03 | 20 | 100.0% | 0.33 / 2.72 | 72% | 0.4% / 8.0% / 18.5% |
| SmolLM2-1.7B-I | 49152 | 2217 | 1.19 | 5 | 100.0% | 0.86 / 3.33 | 49% | 7.3% / 17.7% / 37.5% |
| SmolLM2-1.7B-I | 49152 | 2217 | 1.19 | 10 | 100.0% | 0.54 / 2.77 | 60% | 3.2% / 10.8% / 31.1% |
| SmolLM2-1.7B-I | 49152 | 2217 | 1.19 | 20 | 100.0% | 0.34 / 2.29 | 67% | 1.8% / 6.1% / 24.9% |
| OLMo-2-1B-I | 100352 | 2286 | 1.54 | 5 | 100.0% | 1.24 / 3.74 | 44% | 10.8% / 27.8% / 46.2% |
| OLMo-2-1B-I | 100352 | 2286 | 1.54 | 10 | 100.0% | 0.84 / 3.15 | 51% | 4.2% / 21.4% / 39.6% |
| OLMo-2-1B-I | 100352 | 2286 | 1.54 | 20 | 100.0% | 0.58 / 2.72 | 57% | 1.1% / 15.6% / 33.6% |
| Qwen2.5-1.5B base | 151936 | 2311 | 3.54 | 5 | 100.0% | 2.97 / 5.31 | 31% | 9.7% / 66.1% / 86.8% |
| Qwen2.5-1.5B base | 151936 | 2311 | 3.54 | 10 | 100.0% | 2.45 / 4.65 | 35% | 5.8% / 61.8% / 85.5% |
| Qwen2.5-1.5B base | 151936 | 2311 | 3.54 | 20 | 100.0% | 2.02 / 4.04 | 37% | 4.1% / 56.2% / 84.1% |

### Real tail shape: median local log-log slope of sorted probs, by rank band (uncertain tokens, q̃@20 ≥ 0.15)

| Model | 5–20 | 20–100 | 100–1k | 1k–10k | 10k–V/2 |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-I | 1.14 | 1.29 | 1.48 | 2.05 | 2.72 |
| SmolLM2-1.7B-I | 1.16 | 1.32 | 1.46 | 1.85 | 2.57 |
| OLMo-2-1B-I | 1.18 | 1.24 | 1.32 | 1.57 | 1.93 |
| Qwen2.5-1.5B base | 0.93 | 0.92 | 1.01 | 1.17 | 1.78 |

Runtime (reference Python implementation, all estimators, 1 CPU core): 142–202 µs per token.

## Prior art (quick check, not exhaustive)

Entropy Sentinel ([arXiv 2601.09001](https://arxiv.org/html/2601.09001v3)) uses uncorrected `H_top` at k=20 and says it omits the tail mass, so there is a concrete pipeline this would improve. The [logprobe](https://docs.rs/crate/logprobe/0.1.0) crate reports partial and renormalized top-k entropy and the missing mass, but no tail estimate or bounds. I did not do a full novelty search. The Schur bound is elementary and may exist in older truncated-distribution literature. API availability is also shifting: users report that logprobs were removed on some newer OpenAI models ([forum](https://community.openai.com/t/gpt-5-2-logprobs-support-removed/1378114)).

## Files

- `capture.py`: generation and full-vocab capture. `bench.py`: benchmark. `topk_entropy.py`: the handover implementation, verbatim. `show.py`: text dump.
- `final.json`: all metrics, including the q̃ ≥ 0.30 stratum, D1 relative error and per-temperature values. `final.txt`: readable dump.
- `cap_*.npz`: captured data per model: H_true, top-1000 sorted probabilities and log-spaced tail ranks per token.

---

# Part 2 (20 Dec 2026, evening): improving the tail model

**Result: the mass-matched Gaussian-logit tail (`H_gauss`, suggested by Google's Gemini during the design discussion) is the best estimator tested, and it has zero fitted parameters.** On uncertain tokens it cuts Zipf-match's error by 1.6x to 2.8x and `TE@K`'s by 10x to 19x. It beats the leave-one-model-out linear recalibration (which needs training data) on both Qwen models, ties it on SmolLM2, and trails it by 0.01–0.02 nats on OLMo-2. Bias drops from Zipf's +0.2 to +0.6 nats to between −0.1 and +0.07 nats on the instruct models.

What was tried, all on the same saved captures (no model re-run):
1. **`H_curv`**: a curved tail, ln p_j = ln p_(K) − γ·x − (c/2)·x² with x = ln(j/K). γ is mass-matched per token, as in Zipf. c is one constant per K, chosen on the other three models. The real tails fit this shape: the median fitted curvature on uncertain tokens was 0.09–0.27 on every model. It ties `H_cal` and halves Zipf's error, but it needs that one fitted constant. A per-token adaptive c, predicted from top-K features, was no better and is dropped.
2. **`H_gauss`**: assume the logits behind the unseen tokens are a Gaussian bulk, so the sorted logit at rank r is about σ·Φ⁻¹(1 − r/(V+1)). σ is mass-matched per token. This produces the steepening slope automatically, and its steepness is set by V and σ rather than by a fitted constant. The implementation was checked against an explicit sum over all V ranks and agrees to 5 decimals.

**Remaining failure regime:** on the base model, both curved estimators underestimate by about 0.2–0.4 nats on uncertain tokens. Its tails are flatter (curvature about 0.11–0.15 vs about 0.2 for the instruct models), and there `H_mid` is still competitive. Detection F1 doesn't change: every tail estimator stays within ±0.02 of `H_min`.

**Prior art, quick check:** [Learned Hallucination Detection in Black-Box LLMs (arXiv 2509.04492)](https://arxiv.org/pdf/2509.04492) already uses the uniform-tail upper bound (the `H_max` form, over a K_samp = 50 sampling cutoff) as an error bound on truncated top-K entropy, but doesn't correct the estimate. Entropy Sentinel uses raw `H_top`. I found no paper using the lower bound or a Gaussian-logit tail to reconstruct the entropy, but this was a quick search, not a full literature review.

**Recommended estimator to ship:** report `[H_min, H_max]` plus `H_gauss` as the point estimate. Use `H_min` alone if you only need ranking or triggers.

### Uncertain tokens (q̃ ≥ 0.15): MAE in nats (bias)

| Model | K | n | TE@K | H_zipf | H_cal (fitted) | H_curv (1 constant) | **H_gauss (0 params)** | Gauss vs Zipf | Gauss vs TE@K |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-I | 5 | 386 | 2.05 | 0.45 (+0.40) | 0.28 (+0.22) | 0.24 (+0.16) | **0.19** (+0.07) | 2.4x better | 11x better |
| Qwen2.5-1.5B-I | 10 | 267 | 2.05 | 0.37 (+0.34) | 0.21 (+0.16) | 0.20 (+0.13) | **0.14** (+0.03) | 2.6x better | 14x better |
| Qwen2.5-1.5B-I | 20 | 189 | 1.98 | 0.33 (+0.31) | 0.16 (+0.12) | 0.14 (+0.09) | **0.12** (+0.03) | 2.8x better | 17x better |
| SmolLM2-1.7B-I | 5 | 466 | 2.19 | 0.37 (+0.31) | 0.21 (+0.08) | 0.23 (+0.10) | **0.20** (-0.02) | 1.9x better | 11x better |
| SmolLM2-1.7B-I | 10 | 337 | 2.15 | 0.28 (+0.25) | 0.13 (+0.05) | 0.14 (+0.03) | **0.13** (-0.05) | 2.1x better | 16x better |
| SmolLM2-1.7B-I | 20 | 246 | 2.08 | 0.23 (+0.22) | 0.10 (-0.01) | 0.11 (+0.04) | **0.11** (-0.05) | 2.1x better | 19x better |
| OLMo-2-1B-I | 5 | 654 | 2.55 | 0.42 (+0.31) | 0.27 (-0.01) | 0.28 (+0.03) | **0.27** (-0.09) | 1.6x better | 10x better |
| OLMo-2-1B-I | 10 | 505 | 2.51 | 0.34 (+0.27) | 0.20 (-0.00) | 0.20 (-0.03) | **0.22** (-0.10) | 1.6x better | 12x better |
| OLMo-2-1B-I | 20 | 390 | 2.47 | 0.31 (+0.28) | 0.16 (+0.00) | 0.17 (+0.02) | **0.18** (-0.07) | 1.8x better | 14x better |
| Qwen2.5-1.5B base | 5 | 1253 | 4.88 | 0.68 (+0.61) | 0.54 (-0.44) | 0.48 (-0.38) | **0.41** (-0.26) | 1.7x better | 12x better |
| Qwen2.5-1.5B base | 10 | 1181 | 4.59 | 0.58 (+0.54) | 0.42 (-0.34) | 0.35 (-0.27) | **0.32** (-0.23) | 1.8x better | 14x better |
| Qwen2.5-1.5B base | 20 | 1114 | 4.29 | 0.51 (+0.49) | 0.34 (-0.29) | 0.23 (-0.16) | **0.24** (-0.18) | 2.1x better | 18x better |

### All tokens: MAE in nats

| Model | K | TE@K | H_zipf | H_curv | H_gauss |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-I | 5 | 0.459 | 0.091 | 0.052 | 0.043 |
| Qwen2.5-1.5B-I | 10 | 0.339 | 0.052 | 0.030 | 0.023 |
| Qwen2.5-1.5B-I | 20 | 0.254 | 0.033 | 0.016 | 0.014 |
| SmolLM2-1.7B-I | 5 | 0.568 | 0.089 | 0.058 | 0.051 |
| SmolLM2-1.7B-I | 10 | 0.426 | 0.049 | 0.027 | 0.027 |
| SmolLM2-1.7B-I | 20 | 0.324 | 0.030 | 0.016 | 0.018 |
| OLMo-2-1B-I | 5 | 0.845 | 0.134 | 0.091 | 0.089 |
| OLMo-2-1B-I | 10 | 0.672 | 0.083 | 0.054 | 0.057 |
| OLMo-2-1B-I | 20 | 0.542 | 0.059 | 0.035 | 0.038 |
| Qwen2.5-1.5B base | 5 | 2.713 | 0.374 | 0.270 | 0.228 |
| Qwen2.5-1.5B base | 10 | 2.419 | 0.303 | 0.182 | 0.168 |
| Qwen2.5-1.5B base | 20 | 2.149 | 0.249 | 0.117 | 0.122 |

### Top-10% detection F1 (unchanged story: the bound does the work)

| Model | K | TE@K | H_min | H_zipf | H_curv | H_gauss |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-I | 5 | 0.69 | 0.95 | 0.94 | 0.94 | 0.94 |
| Qwen2.5-1.5B-I | 20 | 0.86 | 0.97 | 0.98 | 0.98 | 0.98 |
| SmolLM2-1.7B-I | 5 | 0.65 | 0.93 | 0.94 | 0.95 | 0.95 |
| SmolLM2-1.7B-I | 20 | 0.79 | 0.96 | 0.99 | 0.98 | 0.98 |
| OLMo-2-1B-I | 5 | 0.64 | 0.92 | 0.93 | 0.93 | 0.93 |
| OLMo-2-1B-I | 20 | 0.81 | 0.95 | 0.96 | 0.97 | 0.97 |
| Qwen2.5-1.5B base | 5 | 0.40 | 0.84 | 0.84 | 0.84 | 0.84 |
| Qwen2.5-1.5B base | 20 | 0.55 | 0.86 | 0.88 | 0.88 | 0.88 |

Curvature constant chosen leave-one-model-out for H_curv: Qwen2.5-1.5B-I K=5: 0.075, Qwen2.5-1.5B-I K=20: 0.1, SmolLM2-1.7B-I K=5: 0.075, SmolLM2-1.7B-I K=20: 0.1, OLMo-2-1B-I K=5: 0.075, OLMo-2-1B-I K=20: 0.1, Qwen2.5-1.5B base K=5: 0.125, Qwen2.5-1.5B base K=20: 0.125.

Runtime: H_gauss 60–94 µs/token (per-token Python + brentq). H_curv 0.14 µs/token vectorised from a lookup table (table build ~1 s per (K, V, c)).

Part 2 files: `lqtail.py` (curved tail, vectorised + lookup table), `gauss_tail.py` (H_gauss as provided), `bench2.py` → `curved.json`, `bench3.py` → `gauss.json`.

---

# Part 3 (20 Dec 2026, night): larger model, real datasets, downstream test

Setup: Qwen2.5-3B-Instruct (bf16 weights, logits in float64) and Qwen2.5-1.5B-Instruct. The questions are the first 40 GSM8K test questions and the first 250 TriviaQA (rc.nocontext validation) questions, the official data. Answers were sampled at T=1.0, giving 8,723 and 8,232 answer tokens. Grading: GSM8K uses the final number (prefers "The answer is N"); TriviaQA uses a normalized alias match. Detection uses each answer's mean or max token entropy, scored by AUROC for "answer is wrong". CIs are a bootstrap over questions. 7–8B was not possible on this box (15 GB RAM, no GPU).

**Result 1: the token-level win holds at 3B and on real prompts.** On uncertain tokens, `H_gauss` is 8x to 17x more accurate than `TE@K` and 1.6x to 2.5x more accurate than Zipf on both models. Its bias is small and positive (+0.04 to +0.11 nats). The bounds covered 100% of tokens. Uncertain tokens are rare on these factual tasks, though: 0.8–6.5% of tokens depending on K and model.

**Result 2: the downstream gain is real but modest, and again it comes from the bound.**
- Truncated entropy does cost detection power. With max aggregation at K=5, `TE@K` loses about 0.10 AUROC against exact entropy on both models.
- `H_gauss` recovers essentially all of it. It matches the exact-entropy AUROC to within ±0.003 in every setting. The gain over `TE@K` is +0.01 to +0.04 with mean aggregation and +0.02 to +0.10 with max aggregation. Most CIs exclude zero; at K=20 with mean aggregation on 1.5B it does not.
- But `H_min` gets within 0.001–0.008 AUROC of `H_gauss` everywhere. For ranking answers by risk, the tail model adds almost nothing over the bound.

**What this means for a paper:** the defensible claim is "top-K truncation measurably hurts entropy-based error detection, especially with max-token aggregation and small K, and a zero-cost correction restores full-entropy performance". The headline is not "H_gauss improves hallucination detection", because `H_min` does the same job. `H_gauss` earns its place where calibrated nats are needed: thresholds shared across models, perplexity reporting and monitoring dashboards.

### Token-level accuracy on real GSM8K + TriviaQA answers (T=1.0)

| Model | K | uncertain tokens (q̃≥0.15) | TE@K MAE | H_zipf MAE (bias) | H_min MAE | **H_gauss MAE (bias)** | Gauss vs TE@K | Gauss vs Zipf | all-token MAE TE@K → H_gauss | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 5 | 329 (3.8%) | 1.34 | 0.28 (+0.26) | 0.57 | **0.17** (+0.11) | 8x | 1.6x | 0.096 → 0.011 | 100.0% |
| Qwen2.5-3B-Instruct | 10 | 148 (1.7%) | 1.42 | 0.23 (+0.21) | 0.59 | **0.13** (+0.05) | 11x | 1.8x | 0.054 → 0.004 | 100.0% |
| Qwen2.5-3B-Instruct | 20 | 72 (0.8%) | 1.39 | 0.19 (+0.19) | 0.54 | **0.08** (+0.04) | 17x | 2.3x | 0.033 → 0.002 | 100.0% |
| Qwen2.5-1.5B-Instruct | 5 | 536 (6.5%) | 1.61 | 0.35 (+0.31) | 0.73 | **0.17** (+0.09) | 9x | 2.0x | 0.165 → 0.016 | 100.0% |
| Qwen2.5-1.5B-Instruct | 10 | 282 (3.4%) | 1.73 | 0.33 (+0.31) | 0.73 | **0.15** (+0.08) | 12x | 2.3x | 0.108 → 0.008 | 100.0% |
| Qwen2.5-1.5B-Instruct | 20 | 185 (2.2%) | 1.62 | 0.25 (+0.24) | 0.64 | **0.10** (+0.05) | 16x | 2.5x | 0.074 → 0.004 | 100.0% |

### Wrong-answer detection AUROC (pooled GSM8K + TriviaQA; per-answer mean or max of token entropy)

| Model | K | agg | H_top | TE@K | H_min | H_gauss | exact H (ceiling) | H_gauss − TE@K [95% CI] | H_gauss − H_min [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 5 | mean | 0.774 | 0.786 | 0.812 | 0.817 | 0.817 | +0.031 [+0.012, +0.051] | +0.005 [-0.000, +0.011] |
| Qwen2.5-3B-Instruct | 5 | max | 0.590 | 0.647 | 0.735 | 0.740 | 0.742 | +0.093 [+0.057, +0.133] | +0.005 [-0.000, +0.010] |
| Qwen2.5-3B-Instruct | 10 | mean | 0.790 | 0.798 | 0.814 | 0.817 | 0.817 | +0.019 [+0.006, +0.033] | +0.003 [-0.001, +0.006] |
| Qwen2.5-3B-Instruct | 10 | max | 0.621 | 0.682 | 0.735 | 0.743 | 0.742 | +0.061 [+0.035, +0.091] | +0.008 [+0.003, +0.014] |
| Qwen2.5-3B-Instruct | 20 | mean | 0.803 | 0.807 | 0.816 | 0.817 | 0.817 | +0.011 [+0.003, +0.019] | +0.002 [-0.001, +0.004] |
| Qwen2.5-3B-Instruct | 20 | max | 0.668 | 0.707 | 0.736 | 0.743 | 0.742 | +0.036 [+0.020, +0.053] | +0.007 [+0.003, +0.011] |
| Qwen2.5-1.5B-Instruct | 5 | mean | 0.804 | 0.828 | 0.857 | 0.864 | 0.861 | +0.037 [+0.016, +0.059] | +0.007 [+0.002, +0.013] |
| Qwen2.5-1.5B-Instruct | 5 | max | 0.625 | 0.747 | 0.843 | 0.846 | 0.844 | +0.099 [+0.056, +0.147] | +0.003 [-0.001, +0.007] |
| Qwen2.5-1.5B-Instruct | 10 | mean | 0.831 | 0.846 | 0.858 | 0.862 | 0.861 | +0.017 [+0.004, +0.031] | +0.004 [+0.001, +0.008] |
| Qwen2.5-1.5B-Instruct | 10 | max | 0.691 | 0.791 | 0.842 | 0.845 | 0.844 | +0.053 [+0.024, +0.086] | +0.003 [-0.002, +0.007] |
| Qwen2.5-1.5B-Instruct | 20 | mean | 0.848 | 0.855 | 0.860 | 0.861 | 0.861 | +0.007 [-0.001, +0.015] | +0.002 [-0.000, +0.004] |
| Qwen2.5-1.5B-Instruct | 20 | max | 0.781 | 0.825 | 0.844 | 0.845 | 0.844 | +0.020 [+0.003, +0.037] | +0.001 [-0.004, +0.004] |

Accuracy at T=1.0 (sampled): Qwen2.5-3B-Instruct: GSM8K 72% of 40, TriviaQA 32% of 250; Qwen2.5-1.5B-Instruct: GSM8K 55% of 40, TriviaQA 25% of 250.

Per-task AUROCs (GSM8K alone has only 40 questions, so wide CIs) are in the ds_*.json files.

Part 3 files: `capture_qa.py` (generation and capture), `downstream.py` (grading, token metrics, AUROC), `part3_tables.py`, `ds_qwen3b.json`, `ds_qwen15b.json`, `qa_qwen3b_texts.json`, `qa_qwen15b_texts.json` (answers and gold), `qa_*.npz` (captures).

## Part 3b: does a fixed threshold in nats carry across models?

The threshold τ is the 85th percentile of the source model's per-answer exact entropy (meant to flag the top 15% riskiest answers). That fixed number is then applied to the target model's estimates. "F1 vs exact" measures how well each estimator reproduces the decisions exact entropy would make with that τ. Script: `transfer.py`, output: `transfer.json`.

| K | agg | source → target | exact-H flag rate | TE@K flag / F1 | H_min flag / F1 | H_gauss flag / F1 |
|---|---|---|---|---|---|---|
| 5 | mean | 1.5B → 3B | 4% | 0% / 0.00 | 0% / 0.00 | 4% / 1.00 |
| 5 | max | 1.5B → 3B | 5% | 0% / 0.00 | 0% / 0.00 | 7% / 0.71 |
| 5 | mean | 3B → 1.5B | 32% | 0% / 0.00 | 21% / 0.79 | 33% / 0.96 |
| 5 | max | 3B → 1.5B | 34% | 0% / 0.00 | 6% / 0.28 | 36% / 0.96 |
| 10 | mean | 1.5B → 3B | 4% | 0% / 0.00 | 2% / 0.70 | 4% / 1.00 |
| 10 | max | 1.5B → 3B | 5% | 0% / 0.00 | 0% / 0.00 | 6% / 0.71 |
| 10 | mean | 3B → 1.5B | 32% | 4% / 0.24 | 24% / 0.86 | 33% / 0.97 |
| 10 | max | 3B → 1.5B | 34% | 0% / 0.00 | 14% / 0.60 | 35% / 0.98 |
| 20 | mean | 1.5B → 3B | 4% | 0% / 0.00 | 3% / 0.76 | 4% / 1.00 |
| 20 | max | 1.5B → 3B | 5% | 0% / 0.00 | 0% / 0.00 | 5% / 0.86 |
| 20 | mean | 3B → 1.5B | 32% | 16% / 0.65 | 28% / 0.93 | 33% / 0.98 |
| 20 | max | 3B → 1.5B | 34% | 0% / 0.00 | 24% / 0.84 | 33% / 0.99 |

**Reading:** `H_gauss` reproduces exact-entropy threshold decisions (F1 0.71–1.00, and 0.96–0.99 in the 3B → 1.5B direction). `TE@K` almost never fires: any threshold above ln K (1.61 nats at K=5) is structurally unreachable. `H_min` under-flags, badly with max aggregation (F1 0.00–0.84). This is the one job where `H_gauss` clearly beats `H_min`.

**Caveat:** the threshold doesn't transfer well across models even with exact entropy. A threshold meant to flag 15% flags 4–5% of the 3B model's answers and 32–34% of the 1.5B model's, because the two models' entropy levels differ. So `H_gauss` makes a threshold mean the same as it would with full logits, but it doesn't make thresholds model-independent. The clean use case is a threshold set in true nats offline (with full logits, or on one model) and deployed where only top-K logprobs are available.
