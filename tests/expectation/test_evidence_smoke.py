"""Smoke tests for expectation classifier evidence helpers."""

from __future__ import annotations

import numpy as np


def test_run_subject_evidence_shapes_and_sign():
    from utils.mvpa import run_subject_evidence

    rng = np.random.default_rng(2)
    pos = rng.normal(size=(20, 6, 30))
    neg = rng.normal(size=(18, 6, 30))
    pos[:, :3, :] += 0.8
    neg[:, :3, :] -= 0.8
    ev = run_subject_evidence(pos, neg, k=3, n_pseudo=8, n_splits=2, seed=0, n_jobs=1)
    assert set(ev) == {"ev_pos", "ev_neg", "sep"}
    assert ev["ev_pos"].shape == (30,)
    assert ev["ev_neg"].shape == (30,)
    assert ev["sep"].shape == (30,)
    assert np.allclose(ev["sep"], ev["ev_pos"] - ev["ev_neg"])
    # positive trials should yield higher DV on average than negative
    assert float(ev["ev_pos"].mean()) > float(ev["ev_neg"].mean())


def test_run_subject_evidence_requires_cv():
    from utils.mvpa import run_subject_evidence

    rng = np.random.default_rng(0)
    pos = rng.normal(size=(1, 4, 10))
    neg = rng.normal(size=(1, 4, 10))
    try:
        run_subject_evidence(pos, neg, n_splits=2, n_pseudo=4, k=2, n_jobs=1)
    except ValueError as exc:
        assert ">=2 trials" in str(exc)
    else:
        raise AssertionError("expected ValueError for insufficient trials")
