"""Benchmark the curved-tail estimator against the handover estimators, leave-one-model-out.

Variants:
  H_zipf     handover Zipf-match (c = 0)
  H_curv     curved tail, one global c per K chosen on the other 3 models (min MAE at q>=0.15)
  H_curv_a   curved tail, per-token c predicted from observable top-K features
             (linear model fitted on the other 3 models' oracle c)
  H_cal      handover outputs linearly recalibrated (from bench.py), for reference
  H_mid      midpoint of the exact bounds
Usage: python bench2.py out.json cap_*.npz
"""
import sys, json, time
import numpy as np
from scipy.stats import spearmanr
from lqtail import h_curved_fast, bounds

KS = [5, 10, 20]
CG = np.round(np.arange(0.0, 0.501, 0.025), 3)


def feats(top, q, pK):
    K = top.shape[1]
    t = q / pK
    slope = np.log(top[:, 0] / pK) / np.log(K)            # observed head steepness
    slope2 = np.log(top[:, K // 2 - 1] / pK) / np.log(2.0)  # steepness of the last half of the top-K
    return np.stack([np.ones_like(q), np.log(t), np.log(pK), slope, slope2, q], 1)


def oracle_c(Hgrid, H):
    """Per token, c on the grid where curved estimate crosses H_true (H decreases in c)."""
    N = len(H)
    out = np.full(N, np.nan)
    d = Hgrid - H[:, None]
    for i in range(N):
        s = d[i]
        if s[0] <= 0:
            out[i] = 0.0
        elif s[-1] >= 0:
            out[i] = CG[-1]
        else:
            k = np.argmax(s < 0)
            out[i] = CG[k - 1] + (CG[k] - CG[k - 1]) * s[k - 1] / (s[k - 1] - s[k])
    return out


def interp_c(Hgrid, c):
    c = np.clip(c, CG[0], CG[-1])
    k = np.clip(np.searchsorted(CG, c) , 1, len(CG) - 1)
    a = (c - CG[k - 1]) / (CG[k] - CG[k - 1])
    r = np.arange(len(c))
    return (1 - a) * Hgrid[r, k - 1] + a * Hgrid[r, k]


def stats(e, H, m):
    err = e[m] - H[m]
    return dict(n=int(m.sum()), MAE=float(np.abs(err).mean()), RMSE=float(np.sqrt((err ** 2).mean())),
                Bias=float(err.mean()), rho=float(spearmanr(e[m], H[m])[0]),
                D1_medrel=float(np.median(np.abs(np.exp(err) - 1))))


def main():
    out = sys.argv[1]
    D = {}
    for f in sys.argv[2:]:
        d = np.load(f, allow_pickle=True)
        D[str(d["model"]).split("/")[-1]] = d
    prev = json.load(open("final.json"))
    G, F, Q, Hs, B = {}, {}, {}, {}, {}
    for n, d in D.items():
        V = int(d["V"])
        for K in KS:
            top = d["top"][:, :K]
            Htop, q, pK, Hmin, Hmax = bounds(top, V)
            G[n, K] = np.stack([h_curved_fast(top, V, c) for c in CG], 1)
            F[n, K] = feats(top, np.maximum(q, 1e-12), pK)
            Q[n, K] = q
            B[n, K] = (Hmin, Hmax)
            Hs[n] = d["H"]
    res = {"c_grid": CG.tolist(), "models": {}}
    for n in D:
        H = Hs[n]
        res["models"][n] = {}
        for K in KS:
            others = [o for o in D if o != n]
            # global c: minimise pooled MAE on uncertain tokens of the other models
            maes = []
            for ci in range(len(CG)):
                errs = np.concatenate([np.abs(G[o, K][Q[o, K] >= .15, ci] - Hs[o][Q[o, K] >= .15]) for o in others])
                maes.append(errs.mean())
            cstar = float(CG[int(np.argmin(maes))])
            Hc = G[n, K][:, int(np.argmin(maes))]
            # adaptive c: regress oracle c on features (tokens with q >= 0.05 only, where c matters)
            X, y = [], []
            for o in others:
                m = Q[o, K] >= .05
                oc = oracle_c(G[o, K][m], Hs[o][m])
                X.append(F[o, K][m]); y.append(oc)
            X, y = np.concatenate(X), np.concatenate(y)
            wts = np.linalg.lstsq(X, y, rcond=None)[0]
            ca = np.clip(F[n, K] @ wts, 0, CG[-1])
            Ha = interp_c(G[n, K], ca)
            Hmin, Hmax = B[n, K]
            Ha = np.clip(Ha, Hmin, Hmax)
            q = Q[n, K]
            # oracle c for this model, for headroom
            m5 = q >= .05
            ests = {"H_zipf": G[n, K][:, 0], "H_curv": Hc, "H_curv_a": Ha, "H_mid": 0.5 * (Hmin + Hmax)}
            kr = {"c_star_global": cstar, "adaptive_w": wts.tolist(), "strata": {}}
            for sname, m in [("all", np.ones_like(q, bool)), ("q>=0.15", q >= .15), ("q>=0.30", q >= .30)]:
                kr["strata"][sname] = {k: stats(v, H, m) for k, v in ests.items()}
                kr["strata"][sname]["H_cal"] = prev["models"][n]["K"][str(K)]["strata"][sname]["H_cal"]
                kr["strata"][sname]["TE_K"] = prev["models"][n]["K"][str(K)]["strata"][sname]["TE_K"]
            # per-temperature, uncertain tokens
            kr["by_temp_q15_MAE"] = {}
            for T in np.unique(D[n]["temp"]):
                mt = (D[n]["temp"] == T) & (q >= .15)
                if mt.sum() >= 5:
                    kr["by_temp_q15_MAE"][str(T)] = {k: float(np.abs(v[mt] - H[mt]).mean()) for k, v in ests.items()}
            res["models"][n][str(K)] = kr
    # runtime of the fast estimator once the table exists
    d = next(iter(D.values())); V = int(d["V"]); top = d["top"][:, :10]
    h_curved_fast(top, V, 0.175); t0 = time.perf_counter()
    for _ in range(20):
        h_curved_fast(top, V, 0.175)
    res["runtime_us_per_token"] = 1e6 * (time.perf_counter() - t0) / (20 * len(top))
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
