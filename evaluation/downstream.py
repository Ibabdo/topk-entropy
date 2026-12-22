"""Grade answers, then (a) token-level entropy accuracy and (b) wrong-answer detection AUROC per estimator.

Usage: python downstream.py <qa.npz> <out.json>
"""
import sys, json, re, string
import numpy as np
from scipy.stats import spearmanr
from scipy.stats import rankdata


def roc_auc_score(y, s):
    y = np.asarray(y); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
from handover_reference import reconstruct_topk_entropy
from gauss_tail import h_gauss_matched

rng = np.random.default_rng(0)


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def grade(item):
    if item["task"] == "gsm8k":
        t = item["text"].replace(",", "")
        m = re.findall(r"answer is\s*\$?\s*(-?\d+(?:\.\d+)?)", t)
        nums = m if m else re.findall(r"-?\d+(?:\.\d+)?", t)
        if not nums:
            return False
        try:
            return abs(float(nums[-1]) - float(item["gold"].replace(",", ""))) < 1e-6
        except ValueError:
            return False
    out = norm(item["text"])
    return any(a and (a == out or re.search(r"\b" + re.escape(a) + r"\b", out)) for a in json.loads(item["gold"]))


def auroc_ci(score, wrong, groups=None, B=2000):
    a = roc_auc_score(wrong, score)
    n = len(wrong); bs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if wrong[i].min() == wrong[i].max():
            continue
        bs.append(roc_auc_score(wrong[i], score[i]))
    return a, np.quantile(bs, [.025, .975]).tolist()


def paired_diff(s1, s2, wrong, B=2000):
    n = len(wrong); d = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if wrong[i].min() == wrong[i].max():
            continue
        d.append(roc_auc_score(wrong[i], s1[i]) - roc_auc_score(wrong[i], s2[i]))
    return [float(roc_auc_score(wrong, s1) - roc_auc_score(wrong, s2)), *np.quantile(d, [.025, .975]).tolist()]


def main():
    f, out = sys.argv[1], sys.argv[2]
    d = np.load(f, allow_pickle=False); V = int(d["V"]); H = d["H"]; qid = d["qid"]
    texts = json.load(open(f.replace(".npz", "_texts.json")))
    correct = np.array([grade(t) for t in texts]); task = np.array([t["task"] for t in texts])
    res = {"model": str(d["model"]), "T": float(d["T"]), "n_tokens": int(len(H)), "V": V,
           "accuracy": {tk: float(correct[task == tk].mean()) for tk in np.unique(task)},
           "n_questions": {tk: int((task == tk).sum()) for tk in np.unique(task)}, "K": {}}
    for K in [5, 10, 20]:
        rows = [reconstruct_topk_entropy(t[:K], V) for t in d["top"]]
        est = {m: np.array([r[m] for r in rows]) for m in ["H_top", "TE_K", "H_min", "H_max", "H_zipf"]}
        est["H_gauss"] = np.array([h_gauss_matched(t[:K], V) for t in d["top"]])
        est["H_mid"] = 0.5 * (est["H_min"] + est["H_max"])
        q = np.array([r["q_tilde"] for r in rows])
        kr = {"coverage": float(np.mean((est["H_min"] <= H + 1e-9) & (H <= est["H_max"] + 1e-9))),
              "frac_q15": float(np.mean(q >= .15)), "tok": {}, "auroc": {}, "auroc_diff": {}}
        meths = ["H_top", "TE_K", "H_min", "H_mid", "H_zipf", "H_gauss"]
        for sname, m in [("all", np.ones_like(q, bool)), ("q>=0.15", q >= .15)]:
            kr["tok"][sname] = {}
            for k in meths:
                e = est[k][m] - H[m]
                kr["tok"][sname][k] = dict(n=int(m.sum()), MAE=float(np.abs(e).mean()), Bias=float(e.mean()),
                                           rho=float(spearmanr(est[k][m], H[m])[0]))
        # sequence-level wrong-answer detection
        est["H_true"] = H
        for tk in list(np.unique(task)) + ["pooled"]:
            sel = np.ones(len(texts), bool) if tk == "pooled" else task == tk
            wrong = (~correct[sel]).astype(int)
            if wrong.min() == wrong.max():
                continue
            kr["auroc"][tk] = {}; kr["auroc_diff"][tk] = {}
            qs = np.where(sel)[0]
            for agg in ["mean", "max"]:
                sc = {}
                for k in meths + ["H_true"]:
                    fn = np.mean if agg == "mean" else np.max
                    sc[k] = np.array([fn(est[k][qid == i]) if (qid == i).any() else 0.0 for i in qs])
                kr["auroc"][tk][agg] = {k: auroc_ci(sc[k], wrong) for k in sc}
                kr["auroc_diff"][tk][agg] = {f"H_gauss-{b}": paired_diff(sc["H_gauss"], sc[b], wrong) for b in ["H_top", "TE_K", "H_min", "H_true"]}
        res["K"][str(K)] = kr
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({"acc": res["accuracy"], "n": res["n_questions"], "tokens": res["n_tokens"]}))
    for K, kr in res["K"].items():
        print(f"K={K} cov={kr['coverage']:.4f} frac_q15={kr['frac_q15']:.3f}")
        for s in ["all", "q>=0.15"]:
            print("  tok", s, " ".join(f"{k}:{v['MAE']:.3f}({v['Bias']:+.2f})" for k, v in kr["tok"][s].items()), "n", kr["tok"][s]["H_gauss"]["n"])
        for tk, a in kr["auroc"].items():
            for agg, v in a.items():
                print(f"  AUROC {tk} {agg}: " + " ".join(f"{k}:{x[0]:.3f}" for k, x in v.items()) + " | diffs " + " ".join(f"{k}:{x[0]:+.3f}[{x[1]:+.3f},{x[2]:+.3f}]" for k, x in kr["auroc_diff"][tk][agg].items()))


if __name__ == "__main__":
    main()
