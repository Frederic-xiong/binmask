# why does gaussian beat +-1 under gradient-step pnp-flow at low m?
# swap the all-ones row: remove it from +-1, add it to gaussian. gamma retuned each time.
#   python ablate_ones.py
import json
import numpy as np
import torch
from common import N, load_data, make_operator, measure, op_norm_sq, psnr
from flow_prior import load_prior
from run_study import GAMMAS
from solvers import pnp_flow

RATIOS, SEEDS = [0.05, 0.1, 0.25], [0, 1, 2]
LABEL = {"pm": "Binary $\\pm$1 (with ones row)", "pm_no_ones": "Binary $\\pm$1, ones row removed",
         "gauss": "Gaussian", "gauss_ones": "Gaussian, ones row added"}

torch.set_num_threads(2)
model = load_prior("prior.pt")
data = load_data(split="test")
idx = torch.randperm(len(data), generator=torch.Generator().manual_seed(1))
xv, xt = data[idx[:32]], data[idx[32:232]]

res = {}
for r in RATIOS:
    for seed in SEEDS:
        pm = make_operator("binary_pm", r, seed)
        ga = make_operator("gaussian", r, seed)
        extra = make_operator("binary_pm", 1.0, seed + 100)[1:2]  # one more random +-1 row
        mats = {"pm": pm, "pm_no_ones": torch.cat([pm[1:], extra]),
                "gauss": ga, "gauss_ones": torch.cat([torch.ones(1, N) / N**0.5, ga[1:]])}
        for k, A in mats.items():
            L = op_norm_sq(A)
            yv, yt = measure(A, xv, 0.01, seed=1), measure(A, xt, 0.01, seed=2)
            gam = max(GAMMAS, key=lambda h: np.mean(psnr(pnp_flow(yv, A, model, 20, h, L=L), xv)))
            p = float(np.mean(psnr(pnp_flow(yt, A, model, 20, gam, seed=3, L=L), xt)))
            res.setdefault(str(r), {}).setdefault(k, []).append(p)
            print(r, seed, k, gam, round(p, 2), flush=True)
json.dump(res, open("ablate_ones.json", "w"), indent=1)

tab = ["\\begin{tabular}{lccc}", "\\toprule",
       "Matrix & " + " & ".join(f"$m/n={r:g}$" for r in RATIOS) + " \\\\", "\\midrule"]
for k in LABEL:
    tab.append(LABEL[k] + " & " + " & ".join(f"{np.mean(res[str(r)][k]):.1f}" for r in RATIOS) + " \\\\")
open("table_ones.tex", "w").write("\n".join(tab + ["\\bottomrule", "\\end{tabular}"]))
print("\n".join(tab))
