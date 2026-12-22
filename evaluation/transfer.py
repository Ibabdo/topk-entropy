"""Cross-model threshold transfer: fix a numeric entropy threshold (nats) on a source model, apply it to a target.

Threshold tau = 85th percentile of the source model's per-answer exact-entropy score (top 15% riskiest).
On the target, each estimator flags answers with score >= tau. We report:
  flag rate (ideal = target's exact-H flag rate), F1 vs the target's exact-H flagged set,
  and precision/recall for wrong answers.
Usage: python transfer.py qa_a.npz qa_b.npz
"""
import sys, json
import numpy as np
from handover_reference import reconstruct_topk_entropy
from gauss_tail import h_gauss_matched
from downstream import grade


def scores(f, K):
    d = np.load(f, allow_pickle=False); V = int(d["V"]); qid = d["qid"]; H = d["H"]
    texts = json.load(open(f.replace(".npz", "_texts.json")))
    wrong = np.array([not grade(t) for t in texts])
    rows = [reconstruct_topk_entropy(t[:K], V) for t in d["top"]]
    est = {"TE_K": np.array([r["TE_K"] for r in rows]), "H_min": np.array([r["H_min"] for r in rows]),
           "H_gauss": np.array([h_gauss_matched(t[:K], V) for t in d["top"]]), "exact": H}
    out = {}
    for agg, fn in [("mean", np.mean), ("max", np.max)]:
        out[agg] = {k: np.array([fn(v[qid == i]) for i in range(len(texts))]) for k, v in est.items()}
    return out, wrong, str(d["model"]).split("/")[-1]


res = {}
for K in [5, 10, 20]:
    S = [scores(f, K) for f in sys.argv[1:3]]
    for (src, _, ns), (tgt, wrong, nt) in [(S[0], S[1]), (S[1], S[0])]:
        for agg in ["mean", "max"]:
            tau = np.quantile(src[agg]["exact"], 0.85)
            ref = tgt[agg]["exact"] >= tau
            row = {"tau": float(tau), "exact_flag_rate": float(ref.mean())}
            for k in ["TE_K", "H_min", "H_gauss", "exact"]:
                fl = tgt[agg][k] >= tau
                tp = (fl & ref).sum(); f1 = 2 * tp / (fl.sum() + ref.sum()) if (fl.sum() + ref.sum()) else 0
                wp = (fl & wrong).sum() / max(fl.sum(), 1); wr = (fl & wrong).sum() / wrong.sum()
                row[k] = dict(flag_rate=float(fl.mean()), F1_vs_exact=float(f1), wrong_precision=float(wp), wrong_recall=float(wr))
            res[f"K{K} {agg} {ns}->{nt}"] = row
json.dump(res, open("transfer.json", "w"), indent=1)
for k, r in res.items():
    print(f"{k:55s} tau={r['tau']:.2f} exact flags {100*r['exact_flag_rate']:.0f}% | " + " ".join(f"{m}: flag {100*r[m]['flag_rate']:.0f}% F1 {r[m]['F1_vs_exact']:.2f} wrongR {r[m]['wrong_recall']:.2f}" for m in ["TE_K", "H_min", "H_gauss"]))
