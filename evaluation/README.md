# Evaluation scripts

These scripts produced every number in `RESULTS.md` and in the technical note. They are research code, kept as run. They are not part of the installed package.

Requirements beyond the package: `torch`, `transformers`, `pandas`, `pyarrow`. Suites A and B ran CPU-only (4 cores, 15 GB RAM). Suite C ran on a 16 GB Apple M4 laptop with mlx 0.33.0 and mlx-lm 0.32.2 (Qwen2.5-7B-Instruct-4bit, revision c26a38f6, and Qwen2.5-1.5B-Instruct-4bit, revision 8b403126). Suite C results and caveats are in `RESULTS_7B.md`.

| Step | Script | Output |
|---|---|---|
| 1. Capture full-softmax distributions, Suite A (4 models × 3 temperatures × 20 prompts) | `capture.py <model> cap_<name>.npz 40` | `cap_*.npz` |
| 2. Benchmark the handover estimators (TE@K, H_min, Zipf, geometric, H_cal) | `bench.py final.json cap_*.npz` | `final.json` |
| 3. Curved log-quadratic tail, leave-one-model-out | `bench2.py curved.json cap_*.npz` | `curved.json` |
| 4. Gaussian-logit tail | `bench3.py cap_*.npz` | `gauss.json` |
| 5. Suite B: answer GSM8K + TriviaQA and capture | `capture_qa.py <model> qa_<name>.npz 40 250 1.0 [bf16]` | `qa_*.npz`, `qa_*_texts.json` |
| 6. Grading, token metrics, wrong-answer AUROC | `downstream.py qa_<name>.npz ds_<name>.json` | `ds_*.json` |
| 7. Threshold transfer | `transfer.py qa_qwen15b.npz qa_qwen3b.npz` | `transfer.json` |
| 8. Suite C: same questions on 4-bit MLX models (Apple silicon; `mlx`, `mlx-lm`) | `capture_qa_mlx.py <model_dir> <label> qa_<name>.npz 40 250 1.0` | `qa_qwen7b_4bit.npz`, `qa_qwen15b_4bit.npz` |
| 9. Suite C scoring | `downstream.py`, `transfer.py` and `part3_tables.py` as in steps 6–7 | `results_7b/ds_*.json`, `results_7b/transfer_*.json` |
| 10. Zipf-vs-H_gauss question-level CIs and the GSM8K cut-off check | `extra_checks.py qa_<name>.npz` (writes to `out/`) | `results_7b/extra_*.json` |

`handover_reference.py` is the original reference implementation (H_top, TE@K, bounds, geometric and Zipf tails), kept verbatim. `gauss_tail.py` is the per-token reference H_gauss solver; the package's `h_gauss(..., exact=True)` matches it to about 1e-7 nats. The captured distributions (`cap_*.npz`, `qa_*.npz`, including the 4-bit Suite C captures in `suite_c/`; about 215 MB) are archived separately; see the data record linked from the main README.
