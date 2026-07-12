"""Smoke: both mean_policy options for subject_tf_condition."""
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
kw = dict(
    crop=(-1.0, 1.0),
    sfreq=100.0,
    baseline=(-0.8, -0.2),
    tmin=-0.5,
    tmax=0.5,
    n_jobs=1,
    keep_single=True,
)

res_a = subject_tf_condition(ep, 18, freqs, mean_policy="baseline_then_average", **kw)
assert res_a is not None
diff = float(np.max(np.abs(res_a["single"].mean(0) - res_a["mean"])))
assert diff < 1e-5, diff

res_b = subject_tf_condition(ep, 18, freqs, mean_policy="average_then_baseline", **kw)
assert res_b is not None
diff2 = float(np.max(np.abs(res_a["single"].mean(0) - res_b["mean"])))
assert diff2 > 1e-6, "policies should differ for logratio"

print("bl_then_avg", res_a["mean"].shape, "max|avg(s)-m|", diff)
print("avg_then_bl", res_b["mean"].shape, "max|avg(s)-m|", diff2)
print("OK", path.name)
