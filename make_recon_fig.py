# example reconstructions at m/n = 0.1, seed 0, tuned settings from s0_info.json
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from common import load_data, make_operator, measure, op_norm_sq, to01
from flow_prior import load_prior
from solvers import pnp_flow, pnp_flow_precond

torch.set_num_threads(2)
info = json.load(open("s0_info.json"))
model = load_prior("prior.pt")
data = load_data(split="test")
idx = torch.randperm(len(data), generator=torch.Generator().manual_seed(1))
x = data[idx[32:40]]  # first 8 test images
rows = [("Ground truth", x)]
for fam, lab in [("binary", "0/1"), ("binary_pm", "$\\pm$1")]:
    A = make_operator(fam, 0.1, 0)
    y = measure(A, x, 0.01, seed=2)
    i = info[f"{fam}@0.1"]
    rows.append((f"{lab}, gradient", pnp_flow(y, A, model, 20, i["gamma"], seed=3, L=op_norm_sq(A))))
    rows.append((f"{lab}, precond.", pnp_flow_precond(y, A, model, 20, i["gamma_p"], seed=3)))
fig, ax = plt.subplots(len(rows), 8, figsize=(8, 5.2))
for r, (name, im) in enumerate(rows):
    for c in range(8):
        ax[r, c].imshow(to01(im[c, 0]), cmap="gray", vmin=0, vmax=1)
        ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    ax[r, 0].set_ylabel(name, fontsize=8, rotation=0, ha="right", va="center")
fig.tight_layout(pad=0.2)
fig.savefig("fig_recon.pdf")
