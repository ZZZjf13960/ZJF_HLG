"""Smoke: feedback subject_tf_condition for marker 188."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from utils.io import list_subjects, load_epochs
from utils.tf import default_freqs, fold_feedback_tf_power, subject_tf_condition

path = list_subjects("feedback", "MDD")[0]
ep = load_epochs(path)
freqs = default_freqs(8, 12, 2)
kw = dict(
    crop=(-2.0, 2.0),
    sfreq=100.0,
    baseline=(-0.4, -0.1),
    tmin=-0.5,
    tmax=0.5,
    n_jobs=1,
    keep_single=True,
)

res = subject_tf_condition(ep, 188, freqs, mean_policy="baseline_then_average", **kw)
assert res is not None
diff = float(np.max(np.abs(res["single"].mean(0) - res["mean"])))
assert diff < 1e-5, diff

# fold helper shape check
dummy = {k: np.zeros((2, 3, 4, 5)) for k in ("c188", "c189", "c198", "c199")}
folded = fold_feedback_tf_power(dummy)
assert set(folded) == {"cong", "conf", "fb_pos", "fb_neg"}
assert folded["cong"].shape == (2, 3, 4, 5)

print("mean", res["mean"].shape, "max|avg(s)-m|", diff)
print("OK", path.name)
