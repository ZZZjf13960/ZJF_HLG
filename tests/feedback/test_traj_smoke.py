"""Smoke tests for feedback state-space trajectory helpers."""

from __future__ import annotations

import numpy as np


def test_subject_trajectory_metrics_on_cong_conf():
    from utils.traj import subject_trajectory_metrics

    rng = np.random.default_rng(3)
    cong = rng.normal(size=(15, 8, 20))
    conf = rng.normal(size=(12, 8, 20))
    cong[:, :3, :] += 0.5
    conf[:, :3, :] -= 0.5
    m = subject_trajectory_metrics(cong, conf, sfreq=200.0)
    assert m["d"].shape == (20,)
    assert m["s_pos"].shape == (20,)
    assert m["s_neg"].shape == (20,)
    assert float(m["d"].mean()) > 0.0
