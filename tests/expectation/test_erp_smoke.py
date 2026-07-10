"""Smoke test: one-subject find_ch_adjacency + ERP prepare."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from utils.io import list_subjects, load_epochs
from utils.erp import channel_adjacency_from_subject, subject_condition_data

paths = list_subjects("expectation", "MDD")
adj, names = channel_adjacency_from_subject(paths[0], ch_type="eeg")
print("adj", adj.shape, "nnz", adj.nnz, "names", names[:3], "...", names[-2:])

ep = load_epochs(paths[0])
data = subject_condition_data(ep, baseline=(-0.5, 0), sfreq=250, tmin=0, tmax=1)
assert data is not None
assert [c.lower() for c in data["ch_names"]] == [c.lower() for c in names]
print("pos", data["pos"].shape, "OK", paths[0].name)
