"""Smoke tests for expectation ERP MVPA helpers."""

from __future__ import annotations

import numpy as np


def test_bootstrap_pseudo_trials_shape():
    from utils.mvpa import bootstrap_pseudo_trials

    rng = np.random.default_rng(0)
    X = rng.normal(size=(15, 8, 20))
    out = bootstrap_pseudo_trials(X, k=4, n_pseudo=12, rng=rng)
    assert out.shape == (12, 8, 20)


def test_run_subject_decoding_range():
    from utils.mvpa import run_subject_decoding

    rng = np.random.default_rng(1)
    # inject a weak class difference on later half of channels
    pos = rng.normal(size=(20, 6, 30))
    neg = rng.normal(size=(18, 6, 30))
    pos[:, :3, :] += 0.8
    neg[:, :3, :] -= 0.8
    sc = run_subject_decoding(
        pos, neg, k=3, n_pseudo=8, n_splits=2, seed=0, n_jobs=1
    )
    assert sc.shape == (30,)
    assert np.all(sc >= 0.0) and np.all(sc <= 1.0)


def test_pack_and_save_cluster(tmp_path):
    from utils.mvpa import pack_clusters, save_cluster

    masks_in = [np.array([True, False, True]), np.array([False, True, False])]
    pvals = [0.01, 0.2]
    masks, ps = pack_clusters(masks_in, pvals)
    path = tmp_path / "c.npz"
    n_sig = save_cluster(path, np.array([1.0, 0.5, 2.0]), masks, ps, thr=1.96, n_subjects=10)
    assert n_sig == 1
    z = np.load(path)
    assert int(z["n_clusters"]) == 2
    assert float(z["threshold"]) == 1.96
