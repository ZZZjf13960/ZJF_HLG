"""Smoke tests for expectation state-space trajectory helpers."""

from __future__ import annotations

import numpy as np


def test_trial_mean_centroids_shape():
    from utils.traj import trial_mean_centroids

    rng = np.random.default_rng(0)
    pos = rng.normal(size=(12, 8, 20))
    neg = rng.normal(size=(10, 8, 20))
    mu_pos, mu_neg = trial_mean_centroids(pos, neg)
    assert mu_pos.shape == (8, 20)
    assert mu_neg.shape == (8, 20)


def test_condition_distance_and_speed():
    from utils.traj import (
        condition_distance,
        subject_trajectory_metrics,
        trajectory_speed,
        zscore_subject_pattern,
    )

    n_ch, n_times = 6, 15
    t = np.linspace(0, 1, n_times)
    mu_pos = np.zeros((n_ch, n_times))
    mu_neg = np.zeros((n_ch, n_times))
    mu_pos[0] = t
    mu_neg[0] = -t
    z_pos, z_neg = zscore_subject_pattern(mu_pos, mu_neg)
    d = condition_distance(z_pos, z_neg)
    assert d.shape == (n_times,)
    assert np.all(d >= 0)
    assert float(d.max()) > float(d.min())

    speed = trajectory_speed(z_pos, sfreq=100.0)
    assert speed.shape == (n_times,)
    assert np.all(speed >= 0)

    pos = np.tile(mu_pos[np.newaxis], (5, 1, 1))
    neg = np.tile(mu_neg[np.newaxis], (5, 1, 1))
    m = subject_trajectory_metrics(pos, neg, sfreq=100.0)
    assert set(m) == {"mu_pos", "mu_neg", "z_pos", "z_neg", "d", "s_pos", "s_neg"}
    assert m["d"].shape == (n_times,)


def test_group_pca_projection_dims():
    from utils.traj import fit_group_pca, project_trajectory, zscore_subject_pattern

    rng = np.random.default_rng(1)
    z_pos_list, z_neg_list = [], []
    for _ in range(4):
        mu_pos = rng.normal(size=(10, 12))
        mu_neg = rng.normal(size=(10, 12))
        zp, zn = zscore_subject_pattern(mu_pos, mu_neg)
        z_pos_list.append(zp)
        z_neg_list.append(zn)

    components, evr = fit_group_pca(z_pos_list, z_neg_list, n_components=2, seed=0)
    assert components.shape == (2, 10)
    assert evr.shape == (2,)
    assert float(evr.sum()) <= 1.0 + 1e-6

    traj = project_trajectory(z_pos_list[0], components)
    assert traj.shape == (12, 2)


def test_baseline_subtraction():
    from utils.traj import baseline_mean, subtract_baseline

    times = np.linspace(-0.2, 1.0, 13)
    curve = np.ones_like(times) * 2.0
    curve[times >= 0] = 5.0
    base = baseline_mean(curve, times, -0.2, 0.0)
    assert base == 2.0
    corrected = subtract_baseline(curve, times, -0.2, 0.0)
    assert np.allclose(corrected[times <= 0], 0.0)
