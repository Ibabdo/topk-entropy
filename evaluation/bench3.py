"""Add H_gauss (mass-matched Gaussian-logit tail) to the curved-tail comparison. Usage: python bench3.py cap_*.npz"""
import sys, json, time
import numpy as np
from scipy.stats import spearmanr
from gauss_tail import h_gauss_matched
from lqtail import h_curved_fast, bounds
from bench import top10_f1
cur = json.load(open('curved.json'))
out = {"models": {}, "runtime_us": {}}
for f in sys.argv[1:]:
    d = np.load(f, allow_pickle=True); n = str(d['model']).split('/')[-1]; V = int(d['V']); H = d['H']
    groups = np.array([f"{t}_{p}" for t, p in zip(d['temp'], d['prompt'])])
    out["models"][n] = {}
    for K in [5, 10, 20]:
        top = d['top'][:, :K]
        t0 = time.perf_counter(); hg = np.array([h_gauss_matched(r, V) for r in top]); out["runtime_us"][f"{n}_K{K}"] = 1e6*(time.perf_counter()-t0)/len(top)
        Htop, q, pK, Hmin, Hmax = bounds(top, V)
        hc = h_curved_fast(top, V, cur['models'][n][str(K)]['c_star_global'])
        hz = h_curved_fast(top, V, 0.0)
        kr = {}
        for s, m in [("all", np.ones_like(q, bool)), ("q>=0.15", q >= .15), ("q>=0.30", q >= .30)]:
            kr[s] = {}
            for name, e in [("H_gauss", hg), ("H_curv", hc), ("H_zipf", hz), ("H_min", Hmin)]:
                err = e[m] - H[m]
                kr[s][name] = dict(n=int(m.sum()), MAE=float(np.abs(err).mean()), RMSE=float(np.sqrt((err**2).mean())), Bias=float(err.mean()), rho=float(spearmanr(e[m], H[m])[0]))
        kr["f1"] = {name: top10_f1(e, H, groups)[0] for name, e in [("H_gauss", hg), ("H_curv", hc), ("H_zipf", hz), ("H_min", Hmin)]}
        kr["by_temp_q15_MAE"] = {str(T): {name: float(np.abs(e[(d['temp']==T)&(q>=.15)] - H[(d['temp']==T)&(q>=.15)]).mean()) for name, e in [("H_gauss", hg), ("H_curv", hc), ("H_zipf", hz)]} for T in np.unique(d['temp']) if ((d['temp']==T)&(q>=.15)).sum() >= 5}
        out["models"][n][str(K)] = kr
json.dump(out, open('gauss.json', 'w'), indent=1)
for n, m in out["models"].items():
    for K, kr in m.items():
        s = kr["q>=0.15"]; a = kr["all"]
        print(f"{n[:22]:22s} K={K:2s} q15: " + " ".join(f"{k}={v['MAE']:.3f}({v['Bias']:+.2f},rho{v['rho']:.3f})" for k, v in s.items()) + f" | all gauss {a['H_gauss']['MAE']:.3f} curv {a['H_curv']['MAE']:.3f} | F1 " + " ".join(f"{k}={v:.3f}" for k, v in kr['f1'].items()))
print({k: round(v) for k, v in out["runtime_us"].items()})
