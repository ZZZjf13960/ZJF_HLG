"""Smoke: one subject TF pipeline."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from utils.io import list_subjects, load_epochs
from utils.tf import default_freqs, subject_tf_condition

path = list_subjects("expectation", "MDD")[0]
ep = load_epochs(path)
freqs = default_freqs(8, 12, 2)  # tiny band for speed
res = subject_tf_condition(
    ep,
    18,
    freqs,
    crop=(-1.0, 1.0),
    sfreq=250.0,
    baseline=(-0.8, -0.2),
    tmin=-0.5,
    tmax=0.5,
    n_jobs=1,
)
assert res is not None
print("single", res["single"].shape, "mean", res["mean"].shape)
print("times", res["times"][[0, -1]], "freqs", res["freqs"])
print("OK", path.name)
