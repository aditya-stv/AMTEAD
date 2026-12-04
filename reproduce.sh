#!/bin/sh
# Re-run every experiment of the paper and rebuild its tables, figures and PDF.
# Needs the CICEV2023 Kaggle mirror (downloaded on first use by kagglehub) and several hours of CPU.
set -e
cd "$(dirname "$0")"

# 1. Benchmark: 17 detectors x 5 protocols x 3 seeds (per-window scores go to results/scores/)
python -u scripts/run_benchmark.py --protocols loato blocked_all --out results
python -u scripts/run_benchmark.py --protocols gaussian_holdout loho chrono_all --out results/part2

# 2. Ablations, sequential detection and the request-level mitigation replay
sh scripts/run_ablations.sh
python -u scripts/run_sequential.py --method AMTEAD

# 3. Released detector (model/) and dataset/log statistics quoted in the text
python -u scripts/train_detector.py --out model
python -u scripts/paper_facts.py

# 4. Tables, figures, number check and PDF
python scripts/make_tables.py
python scripts/make_figures.py
python scripts/check_paper_numbers.py
cd latex && pdflatex -interaction=nonstopmode main.tex && bibtex main \
  && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
