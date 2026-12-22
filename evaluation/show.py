import json,sys
r=json.load(open(sys.argv[1]))
for name,m in r['models'].items():
    print(f"\n=== {name}  n={m['n_tokens']} V={m['V']}  H mean {m['H_true']['mean']:.2f} p90 {m['H_true']['p90']:.2f} max {m['H_true']['max']:.2f}")
    print(" tail slope:", {k:(round(v['all'],2),round(v['q15'],2) if v['q15'] else None) for k,v in m['tail_slope_median'].items()})
    for K,kr in m['K'].items():
        print(f"-- K={K} cov={kr['coverage']:.4f} width={kr['width_mean']:.2f} (q15 {kr['width_mean_q15']}) frac q<.01={kr['frac_q01']:.2f} q>=.15={kr['frac_q15']:.3f} q>=.30={kr['frac_q30']:.3f} byT={kr['by_temp_frac_q15']}")
        for s in ['all','q>=0.15','q>=0.30']:
            print(f"   [{s}]  " + "  ".join(f"{meth}:{v['MAE']:.3f}/{v['RMSE']:.3f}/{v['Bias']:+.2f}/rho{v['rho']:.3f}" for meth,v in kr['strata'][s].items() if v) + (f" n={next(v for v in kr['strata'][s].values() if v)['n']}" if any(kr['strata'][s].values()) else ""))
        print("   F1:", {k:round(v,3) for k,v in kr['f1'].items()}, "diffCI:", {k:[round(x,3) for x in v] for k,v in kr['f1_diff_ci'].items()})
print("runtime us/token:", {k:round(v) for k,v in r['runtime_us'].items()})
