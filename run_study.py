# 3 masks x 4 ratios x {fista, pnp-flow, pnp-flow preconditioned}
# lam / gamma tuned per (mask, ratio) on 32 val images, results on 200 test images
#   python run_study.py --seed 0 --out s0   (then s1, s2)
#   python run_study.py --summarize s0 s1 s2
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from common import FAMILIES, N, condition_number, load_data, make_operator, measure, op_norm_sq, psnr, ssim
from flow_prior import load_prior
from solvers import fista_wavelet, pnp_flow, pnp_flow_precond

LAMS = [1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0]
GAMMAS = [0.5, 1, 2, 4, 8, 16]  # x 1/L
GAMMAS_P = [0.1, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 6, 8, 12]
NAME = {"gaussian": "Gaussian", "binary": "Binary 0/1", "binary_pm": "Binary $\\pm$1"}
METHODS = ["FISTA", "PnP-Flow", "PnP-Flow-P"]
TITLE = {"FISTA": "FISTA", "PnP-Flow": "PnP-Flow", "PnP-Flow-P": "PnP-Flow (precond.)"}


def score(xh, x):
    return np.mean(psnr(xh, x))


def run(a):
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = load_prior(a.prior)
    data = load_data(split="test")
    idx = torch.randperm(len(data), generator=torch.Generator().manual_seed(1))
    xv, xt = data[idx[:32]], data[idx[32 : 32 + a.n_test]]
    rows, info = [], {}
    for fam in FAMILIES:
        for r in a.ratios:
            A = make_operator(fam, r, seed=a.seed)
            L = op_norm_sq(A)
            s = torch.linalg.svdvals(A)
            yv, yt = measure(A, xv, 0.01, seed=1), measure(A, xt, 0.01, seed=2)
            lam = max(LAMS, key=lambda h: score(fista_wavelet(yv, A, h, 1000, L), xv))
            gam = max(GAMMAS, key=lambda h: score(pnp_flow(yv, A, model, 20, h, L=L), xv))
            gp = max(GAMMAS_P, key=lambda h: score(pnp_flow_precond(yv, A, model, 20, h), xv))
            info[f"{fam}@{r}"] = dict(
                cond=condition_number(A), s_max=float(s[0]), s_2=float(s[1]),
                mean_energy=float((A @ torch.ones(N)).norm() ** 2 / N / (s**2).sum()),
                lam=lam, gamma=gam, gamma_p=gp,
                edge=lam in (LAMS[0], LAMS[-1]) or gam in (GAMMAS[0], GAMMAS[-1]) or gp in (GAMMAS_P[0], GAMMAS_P[-1]))
            print(fam, r, info[f"{fam}@{r}"], flush=True)

            def log(method, iters, xh):
                for i, (p, q) in enumerate(zip(psnr(xh, xt), ssim(xh, xt))):
                    rows.append(dict(family=fam, ratio=r, method=method, iters=iters, img=i, psnr=p, ssim=q))

            for it in a.fista_iters:
                log("FISTA", it, fista_wavelet(yt, A, lam, it, L))
            for K in a.steps:
                log("PnP-Flow", K, pnp_flow(yt, A, model, K, gam, seed=3, L=L))
                log("PnP-Flow-P", K, pnp_flow_precond(yt, A, model, K, gp, seed=3))
            # write after every config so a crash doesn't lose everything
            pd.DataFrame(rows).to_csv(a.out + "_results.csv", index=False)
            json.dump(info, open(a.out + "_info.json", "w"), indent=1)


def logx(ax, vals):
    ax.set_xscale("log")
    ax.set_xticks(list(vals))
    ax.set_xticklabels([f"{v:g}" for v in vals])
    ax.minorticks_off()


def summarize(runs):
    d = pd.concat([pd.read_csv(r + "_results.csv") for r in runs])
    info = [json.load(open(r + "_info.json")) for r in runs]
    print("grid edge:", [k for i in info for k, v in i.items() if v["edge"]] or "none")

    def inf(key, f, r):
        return np.mean([i[f"{f}@{r}"][key] for i in info])

    # table at fista 1000 iters / 20 pnp steps (or the max we have, for --quick)
    ref = []
    for m, it in [("FISTA", 1000), ("PnP-Flow", 20), ("PnP-Flow-P", 20)]:
        dm = d[d.method == m]
        ref.append(dm[dm.iters == (it if it in dm.iters.values else dm.iters.max())])
    g = pd.concat(ref).groupby(["ratio", "family", "method"])
    mean, ci = g.psnr.mean().unstack(), 1.96 * g.psnr.std().unstack() / np.sqrt(g.size().unstack())
    ss = g.ssim.mean().unstack()

    tab = ["\\begin{tabular}{llcccc}", "\\toprule",
           "$m/n$ & Mask & $\\kappa$ & FISTA & PnP-Flow & PnP-Flow (precond.) \\\\", "\\midrule"]
    prev = None
    for (r, f), row in mean.iterrows():
        if prev is not None and r != prev:
            tab.append("\\midrule")
        prev = r
        cells = [f"{row[m]:.1f} $\\pm$ {ci.loc[(r, f), m]:.1f} / {ss.loc[(r, f), m]:.2f}" for m in METHODS]
        tab.append(f"{r:g} & {NAME[f]} & {inf('cond', f, r):.1f} & " + " & ".join(cells) + " \\\\")
    open("table_main.tex", "w").write("\n".join(tab + ["\\bottomrule", "\\end{tabular}"]))

    tab = ["\\begin{tabular}{llccc}", "\\toprule",
           "$m/n$ & Mask & $s_{\\max}$ & $s_2$ & Energy in mean direction \\\\", "\\midrule"]
    for r in sorted(d.ratio.unique()):
        for f in FAMILIES:
            tab.append(f"{r:g} & {NAME[f]} & {inf('s_max', f, r):.2f} & {inf('s_2', f, r):.2f} & "
                       f"{100 * inf('mean_energy', f, r):.1f}\\% \\\\")
    open("table_spectrum.tex", "w").write("\n".join(tab + ["\\bottomrule", "\\end{tabular}"]))

    ratios = sorted(d.ratio.unique())
    fig, ax = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for k, m in enumerate(METHODS):
        for f in FAMILIES:
            s = mean.xs(f, level="family")[m]
            ax[k].plot(s.index, s.values, marker="o", label=NAME[f].replace("$\\pm$", "±"))
        logx(ax[k], ratios)
        ax[k].set_xlabel("measurement ratio m/n")
        ax[k].set_title(TITLE[m])
    ax[0].set_ylabel("PSNR (dB)")
    ax[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("fig_ratio.pdf")

    r0 = 0.1 if 0.1 in ratios else ratios[0]
    fig, ax = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for k, m in enumerate(METHODS):
        sub = d[(d.method == m) & (d.ratio == r0)].groupby(["family", "iters"]).psnr.mean()
        for f in FAMILIES:
            ax[k].plot(sub.loc[f].index, sub.loc[f].values, marker="o", label=NAME[f].replace("$\\pm$", "±"))
        logx(ax[k], sorted(sub.index.get_level_values("iters").unique()))
        ax[k].set_title(f"{TITLE[m]}, m/n = {r0:g}")
        ax[k].set_xlabel("iterations" if m == "FISTA" else "network evaluations")
    ax[0].set_ylabel("PSNR (dB)")
    ax[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("fig_iters.pdf")
    print(mean.round(2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prior", default="prior.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="s0")
    p.add_argument("--ratios", nargs="+", type=float, default=[0.05, 0.1, 0.25, 0.5])
    p.add_argument("--steps", nargs="+", type=int, default=[5, 10, 20, 50])
    p.add_argument("--fista_iters", nargs="+", type=int, default=[100, 300, 1000, 3000])
    p.add_argument("--n_test", type=int, default=200)
    p.add_argument("--quick", action="store_true")  # small sanity run, ~2 min
    p.add_argument("--summarize", nargs="+")
    a = p.parse_args()
    if a.summarize:
        summarize(a.summarize)
    else:
        if a.quick:
            a.n_test, a.ratios, a.steps, a.fista_iters = 8, [0.1, 0.25], [5, 10], [30, 100]
        run(a)
