# 0/1 masks and plug-and-play flow matching

Code for "Raw 0/1 Masks Stall Plug-and-Play Flow Matching". Everything runs on CPU.

```
pip install -r requirements.txt
```

```
python flow_prior.py --out prior_new.pt   # optional: retrain the prior, ~2 h on 2 cores (the paper uses the included prior.pt)
python run_study.py --seed 0 --out s0     # ~25 min per seed
python run_study.py --seed 1 --out s1
python run_study.py --seed 2 --out s2
python run_study.py --summarize s0 s1 s2  # tables + figures
python make_recon_fig.py                  # example reconstructions
python ablate_ones.py                     # ones-row ablation, ~15 min
cp table_*.tex fig_*.pdf paper/
cd paper && pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
```

`python run_study.py --quick --out q` is a ~2 min sanity check.

Files: `common.py` (data, sensing matrices, haar, metrics), `flow_prior.py` (unet + rectified flow training), `solvers.py` (fista, pnp-flow, preconditioned pnp-flow), `run_study.py`, `ablate_ones.py`.
