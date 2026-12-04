# Conventional-protocol experiment (paper, Section IV)

This folder reproduces the experiment that shows how much a common evaluation protocol overstates
performance on CICEV2023. The model is a Deep SVDD + contractive autoencoder ensemble on 48 window
features. The protocol has three choices:

- one configuration (`Correct_ID / Random_CS_Off / Gaussian_Off`);
- a random split of overlapping windows;
- min–max normalisation of the scores over the test batch.

| File | Purpose |
|---|---|
| `main_final_ensemble.py` | Trains the ensemble under that protocol and writes `models/amtead_ensemble.pkl` |
| `advanced_features.py`, `deep_svdd_advanced.py`, `contractive_ae.py` | Feature extractor and the two models |
| `models/amtead_ensemble.pkl` | The trained ensemble evaluated in the paper |
| `exp1_reproduce.py` | Scores the saved model under the conventional protocol (93.94 % accuracy). It then re-scores it with normalisation frozen on validation data (88.38 % / 78.62 % TPR / 1.85 % FPR) and measures the sample overlap between training and test windows |
| `exp2_cleaneval.py` | Covers the rest of the experiment: eight retrainings (85.0 ± 9.0 %), a chronological split (AUROC 0.72 ± 0.10), and the saved model on all configurations (AUROC 0.826 at 19.8 % FPR; 0.551 with Gaussian traffic) |
| `common.py`, `amtead_core_names.py` | Shared loaders and feature names |
| `exp1_out.txt`, `exp2_out.txt`, `exp2_results.json` | Output of the runs reported in the paper |

The model was pickled with scikit-learn 1.7.2. Install that version to load it.

```
pip install scikit-learn==1.7.2
cd baseline
python exp1_reproduce.py <dataset_root> . models/amtead_ensemble.pkl <cache_dir>
python exp2_cleaneval.py <dataset_root> . models/amtead_ensemble.pkl <cache_dir>
```

`<dataset_root>` is the folder of the CICEV2023 Kaggle mirror, for example
`~/.cache/kagglehub/datasets/agungpambudi/secure-intrusion-detection-ddos-attacks-profiling/versions/5`.
`<cache_dir>` is any writable folder for intermediate files. `exp1` takes a few minutes and `exp2` about
1.5 hours on a laptop CPU.
