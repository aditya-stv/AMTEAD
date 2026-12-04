# AMTEAD: Multi-Tier Ensemble for Anomaly Detection in EV Charging Infrastructure

Code, released model, results and paper for:

> A. M. Srivastava and P. Charanarur, "AMTEAD: Advanced Multi-Tier Ensemble for Anomaly Detection in
> Electric Vehicle Charging Infrastructure."

AMTEAD detects DDoS floods against the authentication service of EV charging networks. It reads the
hardware performance counters (CPU cycles, instructions, branches) of the charging stations and the grid
server and learns from normal operation only. The pipeline:

1. 25-sample windows, stride 5.
2. LOF on 46 window features, fused with a two-sided 1-D convolutional sequence autoencoder.
3. Robust standardisation and per-host split-conformal thresholds at alpha = 1 %.
4. A CUSUM alarm and five graduated admission tiers.

Live dashboard: https://adityastviitm-amtead.hf.space

## Repository layout

| Path | Contents |
|---|---|
| `amtead/` | The library: data loading and splits, window features, detectors, conformal scoring, CUSUM, mitigation replay, deployable `Detector` |
| `model/` | The released detector: `config.json` with every frozen constant, `LOF.npz`, `SeqAE.pt`, `report.json` |
| `scripts/` | Experiment runners plus the table, figure and number generators (see below) |
| `results/` | Result files behind every number in the paper (`part2/` holds the Gaussian hold-out, LOHO and chronological runs) |
| `latex/` | The paper (`main.tex`, `references.bib`, generated `tables/` and `figures/`, `main.pdf`) |
| `baseline/` | The CAE + Deep SVDD ensemble used in the conventional-protocol experiment (Section IV), with its model and logs |
| `simulator/` | The live console behind the dashboard (FastAPI + WebSocket) |
| `tests/` | Unit tests; dataset-dependent tests skip themselves when the dataset is absent |

## Setup

Python 3.12 was used for the reported results (3.11 works).

```
pip install -r requirements.txt
```

The dataset is CICEV2023 (Kim, Hakak and Ghorbani, PST 2023), from https://www.unb.ca/cic/datasets/cicev2023.html.
The code reads the Kaggle mirror
https://www.kaggle.com/datasets/agungpambudi/secure-intrusion-detection-ddos-attacks-profiling, which
`kagglehub` downloads to `~/.cache/kagglehub/` on first use.

## Reproducing the paper

Everything, in order (several hours on a laptop CPU):

```
sh reproduce.sh
```

or step by step:

| Step | Command | Writes |
|---|---|---|
| Benchmark, 17 detectors x 5 protocols x 3 seeds | `python scripts/run_benchmark.py --protocols loato blocked_all --out results` then `python scripts/run_benchmark.py --protocols gaussian_holdout loho chrono_all --out results/part2` | `results/**/benchmark_per_host.json`, per-window scores |
| Ablations | `sh scripts/run_ablations.sh` | `results/ablation_*.json` |
| Sequential detection and log replay | `python scripts/run_sequential.py --method AMTEAD` | `results/sequential.json` |
| Released detector | `python scripts/train_detector.py --out model` | `model/` |
| Numbers quoted in the text | `python scripts/paper_facts.py` | printed |
| Tables and number macros | `python scripts/make_tables.py` | `latex/tables/*.tex`, `results/SUMMARY.md` |
| Figures | `python scripts/make_figures.py` | `latex/figures/*.pdf` (needs the per-window scores of the benchmark) |
| Check | `python scripts/check_paper_numbers.py` | fails if the paper uses a number that was not generated |
| PDF | in `latex/`: `pdflatex main`, `bibtex main`, `pdflatex main` twice | `latex/main.pdf` |

Every result number in `main.tex` is a `\res{...}` macro generated from `results/` by
`scripts/make_tables.py`. No result is typed by hand. The few dataset statistics in the text (request
rates, charger identities, end-of-run load) are printed by `scripts/paper_facts.py`.

The conventional-protocol experiment (93.94 % accuracy under a random split of one configuration,
0.826 AUROC at 19.8 % FPR on all configurations) is reproduced by the scripts in
[`baseline/`](baseline/README.md).

## Using the released detector

```python
from amtead.inference import Detector
det = Detector.load("model")
scores = det.score(windows, hosts)     # windows: (n, 25, 3) raw counters; hosts: (n,) host ids
state = None
res, state = det.advance(state, scores[0], hosts[0])   # threshold, exceedance, CUSUM, alarm, tier
```

## Live console

```
pip install -r simulator/requirements.txt
python simulator/build_package.py      # once, needs the dataset
cd simulator && uvicorn server:app --port 7860
```

`python simulator/make_deploy_bundle.py` packs the console into a self-contained folder for
Hugging Face Spaces or Docker.

## Tests

```
python -m pytest -q
```
