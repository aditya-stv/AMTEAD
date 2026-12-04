"""Feature names in the order produced by AdvancedFeatureExtractor.extract_features."""
M = ("cycles", "instructions", "branches")
FEATURE_NAMES = []
for p in ("mean", "std", "iqr", "entropy", "cv", "kurt", "skew", "ar1"):
    FEATURE_NAMES += [f"{p}_{m}" for m in M]
FEATURE_NAMES += ["corr_cycles_instructions", "corr_cycles_branches", "corr_instructions_branches"]
for m in M:
    FEATURE_NAMES += [f"roc_mean_{m}", f"roc_std_{m}"]
FEATURE_NAMES += [f"kl_div_{m}" for m in M]
for m in M:
    FEATURE_NAMES += [f"fft_dominant_{m}", f"fft_energy_{m}", f"fft_low_band_{m}", f"fft_high_band_{m}"]
assert len(FEATURE_NAMES) == 48
