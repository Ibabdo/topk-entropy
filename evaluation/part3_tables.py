import json, sys
files = sys.argv[1:]
R = [json.load(open(f)) for f in files]
nm = lambda r: r['model'].split('/')[-1]
print("### Token-level accuracy on real GSM8K + TriviaQA answers (T=1.0)\n")
print("| Model | K | uncertain tokens (q̃≥0.15) | TE@K MAE | H_zipf MAE (bias) | H_min MAE | **H_gauss MAE (bias)** | Gauss vs TE@K | Gauss vs Zipf | all-token MAE TE@K → H_gauss | coverage |")
print("|"+"---|"*11)
for r in R:
    for K in ['5','10','20']:
        k = r['K'][K]; s = k['tok']['q>=0.15']; a = k['tok']['all']
        print(f"| {nm(r)} | {K} | {s['H_gauss']['n']} ({100*k['frac_q15']:.1f}%) | {s['TE_K']['MAE']:.2f} | {s['H_zipf']['MAE']:.2f} ({s['H_zipf']['Bias']:+.2f}) | {s['H_min']['MAE']:.2f} | **{s['H_gauss']['MAE']:.2f}** ({s['H_gauss']['Bias']:+.2f}) | {s['TE_K']['MAE']/s['H_gauss']['MAE']:.0f}x | {s['H_zipf']['MAE']/s['H_gauss']['MAE']:.1f}x | {a['TE_K']['MAE']:.3f} → {a['H_gauss']['MAE']:.3f} | {100*k['coverage']:.1f}% |")
print("\n### Wrong-answer detection AUROC (pooled GSM8K + TriviaQA; per-answer mean or max of token entropy)\n")
print("| Model | K | agg | H_top | TE@K | H_min | H_gauss | exact H (ceiling) | H_gauss − TE@K [95% CI] | H_gauss − H_min [95% CI] |")
print("|"+"---|"*10)
for r in R:
    for K in ['5','10','20']:
        for agg in ['mean','max']:
            a = r['K'][K]['auroc']['pooled'][agg]; dd = r['K'][K]['auroc_diff']['pooled'][agg]
            f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
            print(f"| {nm(r)} | {K} | {agg} | {a['H_top'][0]:.3f} | {a['TE_K'][0]:.3f} | {a['H_min'][0]:.3f} | {a['H_gauss'][0]:.3f} | {a['H_true'][0]:.3f} | {f(dd['H_gauss-TE_K'])} | {f(dd['H_gauss-H_min'])} |")
print("\nAccuracy at T=1.0 (sampled): " + "; ".join(f"{nm(r)}: GSM8K {100*r['accuracy']['gsm8k']:.0f}% of {r['n_questions']['gsm8k']}, TriviaQA {100*r['accuracy']['trivia']:.0f}% of {r['n_questions']['trivia']}" for r in R) + ".")
print("\nPer-task AUROCs (GSM8K alone has only 40 questions, so wide CIs) are in the ds_*.json files.")
