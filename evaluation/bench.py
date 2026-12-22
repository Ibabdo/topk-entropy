"""Benchmark top-K entropy reconstructions against exact full-vocab entropy.

Usage: python bench.py out.json cap_*.npz
"""
import sys, json, time
import numpy as np
from scipy.stats import spearmanr
from handover_reference import reconstruct_topk_entropy

KS = [5, 10, 20]
METHODS = ["H_top", "TE_K", "H_min", "H_mid", "H_geom", "H_zipf", "H_cal"]
rng = np.random.default_rng(0)


def feats(r):
    # features for the fitted (non-zero-parameter) calibration baseline
    return [1.0, r["H_min"], r["H_max"], r["q_tilde"], r["H_geom"], r["H_zipf"]]


def stats(est, H, mask):
    e, h = est[mask], H[mask]
    if len(h) < 5:
        return None
    err = e - h
    return dict(n=int(mask.sum()), MAE=float(np.mean(np.abs(err))), RMSE=float(np.sqrt(np.mean(err ** 2))),
                Bias=float(np.mean(err)), rho=float(spearmanr(e, h)[0]),
                D1_medrel=float(np.median(np.abs(np.exp(err) - 1.0))))


def top10_f1(est, H, groups):
    """Per trace (group): flag top-10% by estimator vs top-10% by truth. Equal set sizes so P=R=F1."""
    f1s = []
    for g in np.unique(groups):
        m = groups == g
        n = max(1, int(round(0.1 * m.sum())))
        t = set(np.argsort(-H[m])[:n]); p = set(np.argsort(-est[m] + 1e-12 * rng.standard_normal(m.sum()))[:n])
        f1s.append(len(t & p) / n)
    return float(np.mean(f1s)), f1s


def main():
    out = sys.argv[1]
    data = {}
    for f in sys.argv[2:]:
        d = np.load(f, allow_pickle=True)
        name = str(d["model"]).split("/")[-1]
        data[name] = d
    res = {"runtime_us": {}, "models": {}}
    # Reconstruct
    R = {}
    for name, d in data.items():
        V = int(d["V"])
        for K in KS:
            rows = []
            t0 = time.perf_counter()
            for top in d["top"]:
                rows.append(reconstruct_topk_entropy(top[:K], V))
            res["runtime_us"][f"{name}_K{K}"] = 1e6 * (time.perf_counter() - t0) / len(rows)
            R[(name, K)] = rows
    # Fitted calibration baseline: least squares on features, leave-one-model-out
    for name in data:
        for K in KS:
            Xtr = np.array([feats(r) for (n2, k2), rows in R.items() if n2 != name and k2 == K for r in rows])
            ytr = np.concatenate([data[n2]["H"] for n2 in data if n2 != name])
            w = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
            for r in R[(name, K)]:
                r["H_cal"] = float(np.dot(feats(r), w))
    for name, d in data.items():
        H = d["H"]; temp = d["temp"]; prompt = d["prompt"]; cat = d["cat"]
        groups = np.array([f"{t}_{p}" for t, p in zip(temp, prompt)])  # trace = one generation
        mres = {"n_tokens": int(len(H)), "V": int(d["V"]),
                "H_true": dict(mean=float(H.mean()), median=float(np.median(H)), p90=float(np.quantile(H, .9)), max=float(H.max())),
                "per_temp": {}, "K": {}}
        for T in np.unique(temp):
            mres["per_temp"][str(T)] = dict(n=int((temp == T).sum()), H_mean=float(H[temp == T].mean()))
        for K in KS:
            rows = R[(name, K)]
            q = np.array([r["q_tilde"] for r in rows])
            for r in rows:
                r["H_mid"] = 0.5 * (r["H_min"] + r["H_max"])
            est = {m: np.array([r[m] for r in rows]) for m in METHODS + ["H_max"]}
            Hmin, Hmax = est["H_min"], est["H_max"]
            cov = float(np.mean((Hmin <= H + 1e-9) & (H <= Hmax + 1e-9)))
            kr = {"coverage": cov, "width_mean": float(np.mean(Hmax - Hmin)),
                  "width_mean_q15": float(np.mean((Hmax - Hmin)[q >= .15])) if (q >= .15).any() else None,
                  "frac_q15": float(np.mean(q >= .15)), "frac_q30": float(np.mean(q >= .30)),
                  "frac_q01": float(np.mean(q < .01)), "by_temp_frac_q15": {}, "strata": {}, "f1": {}}
            for T in np.unique(temp):
                kr["by_temp_frac_q15"][str(T)] = float(np.mean(q[temp == T] >= .15))
            for sname, mask in [("all", np.ones_like(q, bool)), ("q>=0.15", q >= .15), ("q>=0.30", q >= .30),
                                ("q>=0.15_T1.0", (q >= .15) & (temp == 1.0))]:
                kr["strata"][sname] = {m: stats(est[m], H, mask) for m in METHODS}
            f1raw = {}
            for m in METHODS:
                kr["f1"][m], f1raw[m] = top10_f1(est[m], H, groups)
            # paired bootstrap over traces: Zipf / Geom / H_min vs TE_K
            kr["f1_diff_ci"] = {}
            for m in ["H_zipf", "H_geom", "H_min"]:
                diff = np.array(f1raw[m]) - np.array(f1raw["TE_K"])
                bs = [np.mean(rng.choice(diff, len(diff))) for _ in range(2000)]
                kr["f1_diff_ci"][m] = [float(np.mean(diff)), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
            mres["K"][str(K)] = kr
        # Tail-shape diagnostic: local log-log slope of sorted probs at rank bands (uncertain tokens only, K=20)
        ranks = d["tail_ranks"]; lr = d["tailr"]
        q20 = 1 - d["top"][:, :20].sum(1)
        sl = {}
        for a, b in [(5, 20), (20, 100), (100, 1000), (1000, 10000), (10000, int(0.5 * d["V"]))]:
            ia, ib = np.searchsorted(ranks, a), np.searchsorted(ranks, b)
            s = -(lr[:, ib] - lr[:, ia]) / (np.log(ranks[ib]) - np.log(ranks[ia]))
            sl[f"{a}-{b}"] = dict(all=float(np.median(s)), q15=float(np.median(s[q20 >= .15])) if (q20 >= .15).any() else None)
        mres["tail_slope_median"] = sl
        res["models"][name] = mres
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
