"""Smoke test: feedback four-condition ERP + adjacency."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from utils.io import list_subjects, load_epochs
from utils.erp import (
    FB_COND_KEYS,
    channel_adjacency_from_subject,
    subject_feedback_condition_data,
)

paths = list_subjects("feedback", "MDD")
adj, names = channel_adjacency_from_subject(paths[0], ch_type="eeg")
print("adj", adj.shape, "nnz", adj.nnz, "names", names[:3], "...", names[-2:])

ep = load_epochs(paths[0])
data = subject_feedback_condition_data(
    ep, baseline=(-0.2, 0), sfreq=200, tmin=-0.2, tmax=2.5
)
assert data is not None, "missing feedback conditions"
assert [c.lower() for c in data["ch_names"]] == [c.lower() for c in names]
for k in FB_COND_KEYS:
    assert k in data and data[k].ndim == 2
    print(k, data[k].shape)
print("OK", paths[0].name)
