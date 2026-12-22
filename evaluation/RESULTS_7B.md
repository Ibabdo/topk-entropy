# Part 3 repeated at 7B (4-bit), with a 1.5B 4-bit quantization check

21-22 Dec 2026, MacBook Air M4, 16 GB. Same questions, prompts, token limits, T=1.0, grading and estimator code as Part 3 of RESULTS.md.

## Outcome: the bounds hold at 7B; the H_gauss advantage over Zipf does not

1. **Bounds: hold.** `[H_min, H_max]` covered the exact entropy on 100% of 9,212 tokens at K = 5, 10 and 20.
2. **H_gauss against TE@K: holds.** On uncertain tokens it is 8x to 13x more accurate (8x to 17x at 1.5-3B).
3. **H_gauss against Zipf: does not hold.** At 7B they tie. The MAE ratio is 0.9x to 1.0x, against 1.6x to 2.5x at 1.5-3B, and every question-level 95% CI on the difference includes zero. H_gauss now underestimates (bias -0.17 to -0.21 nats) where it slightly overestimated before (+0.04 to +0.11).
4. **Wrong-answer detection with max aggregation: holds.** H_gauss gains +0.066, +0.031 and +0.016 AUROC over TE@K at K = 5, 10 and 20, and all CIs exclude zero. It is within 0.001 of exact entropy, and H_min is within 0.006 of H_gauss.
5. **Wrong-answer detection with mean aggregation: no measurable gain at 7B.** The differences are +0.009, +0.003 and -0.001, and all CIs include zero. TE@K is already within 0.01 of the exact-entropy ceiling.
6. **Threshold transfer: holds.** H_gauss reproduces exact-entropy decisions with F1 0.86 to 1.00. H_min gives 0.00 to 0.95 and TE@K 0.00 to 0.70.

**Suggested wording for the note:** "The bounds and the gain over TE@K held at every size tested. The Gaussian tail beat Zipf at 1.5B and 3B but only matched it on a 4-bit 7B model, with a small negative bias." Do not claim that H_gauss is generally better than Zipf, or that the correction helps mean-aggregated detection at 7B.

## Models and method

| | 7B | 1.5B check |
|---|---|---|
| Weights | mlx-community/Qwen2.5-7B-Instruct-4bit | mlx-community/Qwen2.5-1.5B-Instruct-4bit |
| Revision | c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed | 8b403126fc14f14cfc99bb4cfa72ecbc129ea677 |
| Quantization | MLX affine, 4 bits, group size 64 | same |
| Vocabulary (logit width) | 152,064 | 151,936 |
| Answer tokens | 9,212 | 8,093 |
| Accuracy (sampled) | GSM8K 65% of 40, TriviaQA 40% of 250 | GSM8K 30%, TriviaQA 20% |

mlx 0.33.0, mlx-lm 0.32.2, transformers 5.27.1, numpy 2.5.5, scipy 1.18.1. The logits come out as float16 over the full vocabulary; the softmax and entropy are computed in float64. Sampling uses numpy seed 0, so the random stream differs from the torch runs. Running the scoring script on the saved 3B capture reproduced the published 3B numbers to 2e-16.

### Token-level accuracy on real GSM8K + TriviaQA answers (T=1.0)

| Model | K | uncertain tokens (q̃≥0.15) | TE@K MAE | H_zipf MAE (bias) | H_min MAE | **H_gauss MAE (bias)** | Gauss vs TE@K | Gauss vs Zipf | all-token MAE TE@K → H_gauss | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct-4bit | 5 | 191 (2.1%) | 2.29 | 0.31 (+0.12) | 1.20 | **0.31** (-0.20) | 8x | 1.0x | 0.067 → 0.009 | 100.0% |
| Qwen2.5-7B-Instruct-4bit | 10 | 139 (1.5%) | 2.38 | 0.22 (+0.11) | 1.17 | **0.25** (-0.21) | 9x | 0.9x | 0.050 → 0.005 | 100.0% |
| Qwen2.5-7B-Instruct-4bit | 20 | 110 (1.2%) | 2.28 | 0.17 (+0.13) | 1.03 | **0.17** (-0.17) | 13x | 1.0x | 0.040 → 0.003 | 100.0% |
| Qwen2.5-1.5B-Instruct-4bit | 5 | 683 (8.4%) | 1.67 | 0.35 (+0.30) | 0.76 | **0.19** (+0.07) | 9x | 1.9x | 0.216 → 0.023 | 100.0% |
| Qwen2.5-1.5B-Instruct-4bit | 10 | 382 (4.7%) | 1.75 | 0.33 (+0.30) | 0.74 | **0.15** (+0.06) | 12x | 2.2x | 0.146 → 0.011 | 100.0% |
| Qwen2.5-1.5B-Instruct-4bit | 20 | 233 (2.9%) | 1.73 | 0.29 (+0.28) | 0.69 | **0.11** (+0.06) | 16x | 2.8x | 0.102 → 0.005 | 100.0% |

### Wrong-answer detection AUROC (pooled GSM8K + TriviaQA; per-answer mean or max of token entropy)

| Model | K | agg | H_top | TE@K | H_min | H_gauss | exact H (ceiling) | H_gauss − TE@K [95% CI] | H_gauss − H_min [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct-4bit | 5 | mean | 0.842 | 0.844 | 0.852 | 0.852 | 0.853 | +0.009 [-0.006, +0.022] | +0.000 [-0.004, +0.004] |
| Qwen2.5-7B-Instruct-4bit | 5 | max | 0.724 | 0.766 | 0.825 | 0.832 | 0.833 | +0.066 [+0.035, +0.098] | +0.006 [+0.002, +0.011] |
| Qwen2.5-7B-Instruct-4bit | 10 | mean | 0.849 | 0.849 | 0.853 | 0.853 | 0.853 | +0.003 [-0.008, +0.014] | -0.000 [-0.004, +0.003] |
| Qwen2.5-7B-Instruct-4bit | 10 | max | 0.773 | 0.801 | 0.827 | 0.832 | 0.833 | +0.031 [+0.010, +0.053] | +0.006 [+0.002, +0.010] |
| Qwen2.5-7B-Instruct-4bit | 20 | mean | 0.854 | 0.853 | 0.853 | 0.852 | 0.853 | -0.001 [-0.011, +0.008] | -0.001 [-0.004, +0.001] |
| Qwen2.5-7B-Instruct-4bit | 20 | max | 0.806 | 0.816 | 0.828 | 0.832 | 0.833 | +0.016 [+0.003, +0.031] | +0.004 [+0.001, +0.008] |
| Qwen2.5-1.5B-Instruct-4bit | 5 | mean | 0.783 | 0.808 | 0.841 | 0.849 | 0.848 | +0.041 [+0.017, +0.067] | +0.008 [+0.001, +0.016] |
| Qwen2.5-1.5B-Instruct-4bit | 5 | max | 0.630 | 0.764 | 0.843 | 0.848 | 0.848 | +0.085 [+0.047, +0.127] | +0.006 [+0.001, +0.012] |
| Qwen2.5-1.5B-Instruct-4bit | 10 | mean | 0.806 | 0.823 | 0.844 | 0.849 | 0.848 | +0.026 [+0.009, +0.044] | +0.005 [+0.000, +0.011] |
| Qwen2.5-1.5B-Instruct-4bit | 10 | max | 0.698 | 0.797 | 0.845 | 0.849 | 0.848 | +0.052 [+0.026, +0.082] | +0.004 [-0.001, +0.010] |
| Qwen2.5-1.5B-Instruct-4bit | 20 | mean | 0.823 | 0.834 | 0.846 | 0.849 | 0.848 | +0.015 [+0.004, +0.027] | +0.003 [-0.000, +0.007] |
| Qwen2.5-1.5B-Instruct-4bit | 20 | max | 0.776 | 0.820 | 0.845 | 0.850 | 0.848 | +0.029 [+0.012, +0.049] | +0.004 [+0.001, +0.009] |

Accuracy at T=1.0 (sampled): Qwen2.5-7B-Instruct-4bit: GSM8K 65% of 40, TriviaQA 40% of 250; Qwen2.5-1.5B-Instruct-4bit: GSM8K 30% of 40, TriviaQA 20% of 250.

Per-task AUROCs (GSM8K alone has only 40 questions, so wide CIs) are in the ds_*.json files.

## H_gauss against Zipf, with question-level CIs

MAE(H_gauss) - MAE(H_zipf) on uncertain tokens, bootstrap over questions. Negative favours H_gauss.

| Model | K | uncertain tokens | difference [95% CI] |
|---|---|---|---|
| 7B 4-bit | 5 | 191 from 100 questions | -0.005 [-0.055, +0.043] |
| 7B 4-bit | 10 | 139 from 79 questions | +0.034 [-0.010, +0.076] |
| 7B 4-bit | 20 | 110 from 65 questions | +0.001 [-0.037, +0.041] |
| 1.5B 4-bit | 5 | 683 from 191 questions | -0.162 [-0.200, -0.130] |
| 1.5B 4-bit | 10 | 382 from 154 questions | -0.181 [-0.217, -0.148] |
| 1.5B 4-bit | 20 | 233 from 126 questions | -0.185 [-0.221, -0.151] |
| 3B bf16 (recomputed from the saved capture) | 5 | 329 from 140 questions | -0.111 [-0.139, -0.090] |
| 3B bf16 (recomputed from the saved capture) | 10 | 148 from 89 questions | -0.101 [-0.130, -0.075] |
| 3B bf16 (recomputed from the saved capture) | 20 | 72 from 54 questions | -0.109 [-0.138, -0.081] |

## Threshold transfer

As in Part 3b: tau is the source model's 85th percentile of per-answer exact entropy. Cells are flag rate / F1 against exact-entropy decisions. 3B is the original bf16 capture.

| K | agg | source → target | tau (nats) | exact flag rate | TE@K | H_min | H_gauss |
|---|---|---|---|---|---|---|---|
| 5 | mean | 7B-4bit → 1.5B-4bit | 1.28 | 36% | 1% / 0.07 | 25% / 0.82 | 37% / 0.98 |
| 5 | max | 7B-4bit → 1.5B-4bit | 3.68 | 30% | 0% / 0.00 | 2% / 0.13 | 35% / 0.93 |
| 5 | mean | 1.5B-4bit → 7B-4bit | 2.09 | 8% | 0% / 0.00 | 2% / 0.43 | 7% / 0.93 |
| 5 | max | 1.5B-4bit → 7B-4bit | 4.46 | 9% | 0% / 0.00 | 0% / 0.00 | 8% / 0.86 |
| 10 | mean | 7B-4bit → 1.5B-4bit | 1.28 | 36% | 8% / 0.36 | 30% / 0.90 | 36% / 1.00 |
| 10 | max | 7B-4bit → 1.5B-4bit | 3.68 | 30% | 0% / 0.00 | 6% / 0.31 | 31% / 0.96 |
| 10 | mean | 1.5B-4bit → 7B-4bit | 2.09 | 8% | 0% / 0.00 | 3% / 0.58 | 7% / 0.93 |
| 10 | max | 1.5B-4bit → 7B-4bit | 4.46 | 9% | 0% / 0.00 | 0% / 0.07 | 8% / 0.94 |
| 20 | mean | 7B-4bit → 1.5B-4bit | 1.28 | 36% | 19% / 0.70 | 33% / 0.95 | 37% / 1.00 |
| 20 | max | 7B-4bit → 1.5B-4bit | 3.68 | 30% | 0% / 0.00 | 13% / 0.62 | 31% / 0.98 |
| 20 | mean | 1.5B-4bit → 7B-4bit | 2.09 | 8% | 0% / 0.09 | 3% / 0.62 | 7% / 0.93 |
| 20 | max | 1.5B-4bit → 7B-4bit | 4.46 | 9% | 0% / 0.00 | 3% / 0.54 | 9% / 0.98 |
| 5 | mean | 7B-4bit → 3B | 1.28 | 16% | 0% / 0.00 | 7% / 0.63 | 17% / 0.95 |
| 5 | max | 7B-4bit → 3B | 3.68 | 10% | 0% / 0.00 | 0% / 0.00 | 12% / 0.88 |
| 5 | mean | 3B → 7B-4bit | 1.33 | 13% | 0% / 0.05 | 7% / 0.70 | 12% / 0.96 |
| 5 | max | 3B → 7B-4bit | 3.25 | 21% | 0% / 0.00 | 4% / 0.36 | 18% / 0.93 |
| 10 | mean | 7B-4bit → 3B | 1.28 | 16% | 2% / 0.23 | 9% / 0.74 | 16% / 0.98 |
| 10 | max | 7B-4bit → 3B | 3.68 | 10% | 0% / 0.00 | 0% / 0.07 | 11% / 0.92 |
| 10 | mean | 3B → 7B-4bit | 1.33 | 13% | 2% / 0.27 | 9% / 0.80 | 13% / 0.96 |
| 10 | max | 3B → 7B-4bit | 3.25 | 21% | 0% / 0.00 | 8% / 0.57 | 19% / 0.95 |
| 20 | mean | 7B-4bit → 3B | 1.28 | 16% | 6% / 0.52 | 11% / 0.84 | 16% / 0.99 |
| 20 | max | 7B-4bit → 3B | 3.68 | 10% | 0% / 0.00 | 3% / 0.47 | 10% / 0.95 |
| 20 | mean | 3B → 7B-4bit | 1.33 | 13% | 4% / 0.47 | 10% / 0.85 | 13% / 0.96 |
| 20 | max | 3B → 7B-4bit | 3.25 | 21% | 0% / 0.00 | 11% / 0.70 | 19% / 0.97 |

As before, the thresholds themselves do not carry across models: a 15% threshold flags 8% to 36% of the target's answers even with exact entropy.

## Size or quantization?

At 1.5B, 4-bit weights left the estimator results nearly unchanged: H_gauss still beats Zipf by 1.9x to 2.8x with a positive bias (+0.06 to +0.07). So quantization alone did not cause the 7B result at 1.5B scale. That points to the 7B model itself but does not prove it, because an unquantized 7B was not run. 4-bit did cost the 1.5B model accuracy (GSM8K 55% to 30% of 40, TriviaQA 25% to 20% of 250; separate random samples, so partly noise).

## Caveats

- One 7B model from one family (Qwen2.5), one sampling seed, 4-bit only.
- Uncertain tokens are rare at 7B: 191, 139 and 110 at K = 5, 10 and 20, and 90% to 99% of them come from TriviaQA.
- 12 of the 40 GSM8K answers at 7B hit the 256-token limit and were graded wrong (9 at 3B bf16, 5 at 1.5B 4-bit). Dropping them changes no conclusion: the max-aggregation gains become +0.073, +0.036 and +0.019, and the mean-aggregation CIs still include zero.
- AUROC intervals resample questions; they do not cover variation between sampling seeds.

## Files

`capture_qa_mlx.py` (capture), `downstream.py`, `part3_tables.py`, `transfer.py`, `topk_entropy.py`, `gauss_tail.py` (from Part 3; only change: npz files load with allow_pickle=False), `extra_checks.py` (CIs and cut-off check), and in `out/`: `ds_*`, `transfer_*`, `extra_*`, answer texts and the `.npz` captures (exact entropy and top 1,000 probabilities per token).

The two 4-bit `.npz` captures (69 MB) are too large for the project folder. They are on the Mac in `~/topk-entropy-7b/out/`.
