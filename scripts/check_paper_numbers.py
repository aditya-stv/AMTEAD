"""Fail if the paper uses a \\res{...} number that make_tables.py did not generate."""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tex = open(os.path.join(ROOT, "latex", "main.tex"), encoding="utf-8").read()
nums = open(os.path.join(ROOT, "latex", "tables", "numbers.tex"), encoding="utf-8").read()
used = sorted(set(re.findall(r"\\res\{([^}]*)\}", tex)))
have = set(re.findall(r"res@(.*?)\\endcsname", nums))
missing = [k for k in used if k not in have]
print(f"{len(used)} numbers used, {len(missing)} missing: {missing}")
sys.exit(1 if missing else 0)
