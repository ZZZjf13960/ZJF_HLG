"""Smoke: one subject TF — single per-trial BL vs mean avg-then-BL."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from utils.io import list_subjects, load_epochs
from utils.tf import default_freqs, subject_tf_condition

path = list_subjects("expectation", "MDD")[0]
ep = load_epochs(path)
freqs = default_freqs(8, 12, 2)
res = subject_tf_condition(
    ep,
    18,
    freqs,
    crop=(-1.0, 1.0),
    sfreq=100.0,
    baseline=(-0.8, -0.2),
    tmin=-0.5,
    tmax=0.5,
    n_jobs=1,
)
assert res is not None
assert res["single"].ndim == 4
assert res["mean"].ndim == 3
naive = res["single"].mean(0)
diff = float(np.max(np.abs(naive - res["mean"])))
print("single", res["single"].shape, "mean", res["mean"].shape)
print("max|avg(single)-mean|", diff)
print("OK", path.name)
