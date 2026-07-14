"""Smoke tests for feedback congruency MVPA helpers."""

from __future__ import annotations

import numpy as np


def test_subject_feedback_congruency_trials_fold():
    from utils.erp import subject_feedback_congruency_trials
    from utils.io import list_subjects, load_epochs

    paths = list_subjects("feedback", "MDD")
    assert paths, "no MDD feedback subjects"
    # prefer a subject that is not MDD003 for the smoke path
    path = next((p for p in paths if p.stem != "MDD003"), paths[0])
    ep = load_epochs(path)
    data = subject_feedback_congruency_trials(
        ep, baseline=(-0.2, 0.0), sfreq=200.0, tmin=-0.2, tmax=0.5, min_trials=2
    )
    assert data is not None
    assert data["cong"].ndim == 3 and data["conf"].ndim == 3
    assert data["cong"].shape[0] == int(data["n_c188"]) + int(data["n_c199"])
    assert data["conf"].shape[0] == int(data["n_c189"]) + int(data["n_c198"])
    assert data["cong"].shape[1:] == data["conf"].shape[1:]


def test_congruency_decoding_range():
    from utils.mvpa import run_subject_decoding

    rng = np.random.default_rng(2)
    cong = rng.normal(size=(16, 6, 25))
    conf = rng.normal(size=(14, 6, 25))
    cong[:, :3, :] += 0.7
    conf[:, :3, :] -= 0.7
    sc = run_subject_decoding(cong, conf, k=3, n_pseudo=8, n_splits=2, seed=0, n_jobs=1)
    assert sc.shape == (25,)
    assert np.all(sc >= 0.0) and np.all(sc <= 1.0)
