"""Follow-up checks on Part 3 at 7B: question-level CIs on H_gauss vs H_zipf error, where the
error comes from, and AUROC without GSM8K answers cut off at the 256-token limit.
Usage: python extra_checks.py <qa.npz>"""
import sys, json
import numpy as np
from handover_reference import reconstruct_topk_entropy
from gauss_tail import h_gauss_matched
from downstream import grade, roc_auc_score, paired_diff
f = sys.argv[1]
d = np.load(f); V = int(d["V"]); H = d["H"]; qid = d["qid"]; top = d["top"]
texts = json.load(open(f.replace(".npz", "_texts.json")))
gsm = np.array([t["task"] == "gsm8k" for t in texts]); wrong = np.array([not grade(t) for t in texts]).astype(int)
n = np.bincount(qid, minlength=len(texts)); cut = gsm & (n == 256)
rng = np.random.default_rng(0); R = {"model": str(d["model"]), "n_cut_off_gsm8k": int(cut.sum()), "K": {}}
for K in [5, 10, 20]:
    rows = [reconstruct_topk_entropy(t[:K], V) for t in top]
    q = np.array([r["q_tilde"] for r in rows]); m = q >= .15
    E = {k: np.array([r[k] for r in rows]) for k in ["TE_K", "H_min", "H_zipf"]}
    E["H_gauss"] = np.array([h_gauss_matched(t[:K], V) for t in top])
    g, z, t = (E[k] - H for k in ["H_gauss", "H_zipf", "TE_K"])
    ds = np.bincount(qid[m], (np.abs(g) - np.abs(z))[m], minlength=len(texts)); c = np.bincount(qid[m], minlength=len(texts))
    b = [ds[i].sum() / c[i].sum() for i in rng.integers(0, len(texts), (4000, len(texts)))]
    k = {"n": int(m.sum()), "n_questions": int((c > 0).sum()), "gsm8k_share": float(gsm[qid[m]].mean()),
         "MAE_gauss_minus_zipf": [float(ds.sum() / c.sum()), *np.quantile(b, [.025, .975]).tolist()], "by_H": {}}
    for lo, hi in [(0, 2), (2, 4), (4, 6), (6, 12)]:
        s = m & (H >= lo) & (H < hi)
        if s.any(): k["by_H"][f"{lo}-{hi}"] = dict(n=int(s.sum()), q=float(q[s].mean()), TE=float(np.abs(t[s]).mean()), gauss=[float(np.abs(g[s]).mean()), float(g[s].mean())], zipf=[float(np.abs(z[s]).mean()), float(z[s].mean())])
    keep = np.where(~cut)[0]; k["auroc_no_cutoff"] = {}
    for agg, fn in [("mean", np.mean), ("max", np.max)]:
        S = {e: np.array([fn(v[qid == i]) for i in keep]) for e, v in {**E, "exact": H}.items()}
        k["auroc_no_cutoff"][agg] = {**{e: roc_auc_score(wrong[keep], s) for e, s in S.items()}, "gauss-TE": paired_diff(S["H_gauss"], S["TE_K"], wrong[keep]), "gauss-Hmin": paired_diff(S["H_gauss"], S["H_min"], wrong[keep])}
    R["K"][K] = k
json.dump(R, open("out/extra_" + f.split("/")[-1].replace(".npz", ".json"), "w"), indent=1)
r = lambda o: {k: r(v) for k, v in o.items()} if isinstance(o, dict) else [r(x) for x in o] if isinstance(o, list) else round(o, 3) if isinstance(o, float) else o
print(R["model"], "cut", R["n_cut_off_gsm8k"], "wrong among cut", int(wrong[cut].sum()))
for K, k in R["K"].items(): print(K, json.dumps(r(k)))
