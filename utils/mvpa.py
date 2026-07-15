"""MVPA helpers: bootstrap pseudo-trials, sliding decoding, time-cluster tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def bootstrap_pseudo_trials(
    X: np.ndarray,
    k: int,
    n_pseudo: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Average k trials with replacement → n_pseudo pseudo-trials.

    Parameters
    ----------
    X : (n_trials, n_ch, n_times)
    Returns
    -------
    (n_pseudo, n_ch, n_times)
    """
    n_trials = X.shape[0]
    if n_trials < 1:
        raise ValueError("Need at least 1 trial to bootstrap")
    out = np.empty((n_pseudo, X.shape[1], X.shape[2]), dtype=np.float64)
    for i in range(n_pseudo):
        idx = rng.integers(0, n_trials, size=k)
        out[i] = X[idx].mean(axis=0)
    return out


def run_subject_decoding(
    pos: np.ndarray,
    neg: np.ndarray,
    k: int = 4,
    n_pseudo: int = 100,
    n_splits: int = 5,
    seed: int = 42,
    n_jobs: int = 15,
) -> np.ndarray:
    """Trial-wise CV then within-fold bootstrap → (n_times,) mean AUC.

    Split original trials first so train/test never share raw trials; bootstrap
    pseudo-trials only inside each fold's train and test sets.
    """
    from mne.decoding import SlidingEstimator
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X_all = np.concatenate([pos, neg], axis=0)
    y_all = np.concatenate(
        [np.ones(pos.shape[0], dtype=np.int64), np.zeros(neg.shape[0], dtype=np.int64)]
    )
    n_min = int(min(pos.shape[0], neg.shape[0]))
    n_splits = min(n_splits, n_min)
    if n_splits < 2:
        raise ValueError(f"Need >=2 trials/class for CV; got pos={pos.shape[0]} neg={neg.shape[0]}")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_scores = []
    for fold_i, (tr, te) in enumerate(cv.split(X_all, y_all)):
        rng = np.random.default_rng(seed + fold_i + 1)
        y_tr, y_te = y_all[tr], y_all[te]
        pos_tr, neg_tr = X_all[tr][y_tr == 1], X_all[tr][y_tr == 0]
        pos_te, neg_te = X_all[te][y_te == 1], X_all[te][y_te == 0]
        if min(len(pos_tr), len(neg_tr), len(pos_te), len(neg_te)) < 1:
            continue
        Xp_tr = bootstrap_pseudo_trials(pos_tr, k=k, n_pseudo=n_pseudo, rng=rng)
        Xn_tr = bootstrap_pseudo_trials(neg_tr, k=k, n_pseudo=n_pseudo, rng=rng)
        Xp_te = bootstrap_pseudo_trials(pos_te, k=k, n_pseudo=n_pseudo, rng=rng)
        Xn_te = bootstrap_pseudo_trials(neg_te, k=k, n_pseudo=n_pseudo, rng=rng)
        X_train = np.concatenate([Xp_tr, Xn_tr], axis=0)
        X_test = np.concatenate([Xp_te, Xn_te], axis=0)
        y_bal = np.concatenate(
            [np.ones(n_pseudo, dtype=np.int64), np.zeros(n_pseudo, dtype=np.int64)]
        )
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(solver="liblinear", max_iter=1000),
        )
        sliding = SlidingEstimator(clf, scoring="roc_auc", n_jobs=n_jobs, verbose=True)
        sliding.fit(X_train, y_bal)
        fold_scores.append(np.asarray(sliding.score(X_test, y_bal), dtype=np.float64))
    if not fold_scores:
        raise RuntimeError("No valid CV folds for subject decoding")
    return np.mean(fold_scores, axis=0)


def run_subject_evidence(
    pos: np.ndarray,
    neg: np.ndarray,
    k: int = 4,
    n_pseudo: int = 100,
    n_splits: int = 5,
    seed: int = 42,
    n_jobs: int = 15,
) -> dict[str, np.ndarray]:
    """Trial-wise CV → out-of-fold decision values on raw hold-out trials.

    Train on bootstrap pseudo-trials per fold; score raw test trials with
    ``decision_function``. Returns per-subject evidence curves:

    - ``ev_pos``: mean DV on positive trials (n_times,)
    - ``ev_neg``: mean DV on negative trials (n_times,)
    - ``sep``: ev_pos - ev_neg (n_times,)
    """
    from mne.decoding import SlidingEstimator
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X_all = np.concatenate([pos, neg], axis=0)
    y_all = np.concatenate(
        [np.ones(pos.shape[0], dtype=np.int64), np.zeros(neg.shape[0], dtype=np.int64)]
    )
    n_times = X_all.shape[2]
    dv_all = np.full((X_all.shape[0], n_times), np.nan, dtype=np.float64)

    n_min = int(min(pos.shape[0], neg.shape[0]))
    n_splits = min(n_splits, n_min)
    if n_splits < 2:
        raise ValueError(f"Need >=2 trials/class for CV; got pos={pos.shape[0]} neg={neg.shape[0]}")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_i, (tr, te) in enumerate(cv.split(X_all, y_all)):
        rng = np.random.default_rng(seed + fold_i + 1)
        y_tr = y_all[tr]
        pos_tr, neg_tr = X_all[tr][y_tr == 1], X_all[tr][y_tr == 0]
        if min(len(pos_tr), len(neg_tr)) < 1:
            continue
        Xp_tr = bootstrap_pseudo_trials(pos_tr, k=k, n_pseudo=n_pseudo, rng=rng)
        Xn_tr = bootstrap_pseudo_trials(neg_tr, k=k, n_pseudo=n_pseudo, rng=rng)
        X_train = np.concatenate([Xp_tr, Xn_tr], axis=0)
        y_bal = np.concatenate(
            [np.ones(n_pseudo, dtype=np.int64), np.zeros(n_pseudo, dtype=np.int64)]
        )
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(solver="liblinear", max_iter=1000),
        )
        sliding = SlidingEstimator(clf, n_jobs=n_jobs, verbose=False)
        sliding.fit(X_train, y_bal)
        dv_te = np.asarray(sliding.decision_function(X_all[te]), dtype=np.float64)
        if dv_te.ndim == 1:
            dv_te = dv_te[:, np.newaxis]
        dv_all[te] = dv_te

    if np.isnan(dv_all).any():
        raise RuntimeError("Incomplete out-of-fold decision values for subject")

    pos_mask = y_all == 1
    neg_mask = y_all == 0
    ev_pos = dv_all[pos_mask].mean(axis=0)
    ev_neg = dv_all[neg_mask].mean(axis=0)
    return {"ev_pos": ev_pos, "ev_neg": ev_neg, "sep": ev_pos - ev_neg}


def _t_threshold(df: int, alpha: float = 0.05, tail: int = 0) -> float:
    from scipy import stats

    if tail == 0:
        return float(stats.t.ppf(1 - alpha / 2, df))
    if tail == 1:
        return float(stats.t.ppf(1 - alpha, df))
    if tail == -1:
        return float(-stats.t.ppf(1 - alpha, df))
    raise ValueError(f"tail must be -1, 0, or 1; got {tail}")


def pack_clusters(clusters, pvals):
    masks, ps = [], []
    for c, p in zip(clusters, pvals):
        masks.append(np.asarray(c, dtype=bool))
        ps.append(float(p))
    return masks, np.asarray(ps, dtype=float)


def save_cluster(path: Path, t_obs, masks, ps, thr: float, **extra) -> int:
    np.savez_compressed(
        path,
        t_obs=t_obs,
        pvals=ps,
        threshold=float(thr),
        n_clusters=len(masks),
        **{f"mask_{i}": m for i, m in enumerate(masks)},
        **extra,
    )
    return int(np.sum(ps < 0.05)) if len(ps) else 0


def run_1samp_time(
    X: np.ndarray,
    chance: float = 0.5,
    tail: int = 1,
    n_perm: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
):
    """1-sample cluster test of X vs chance along time. X: (n_subj, n_times)."""
    from mne.stats import permutation_cluster_1samp_test, ttest_1samp_no_p

    data = np.asarray(X, dtype=np.float64) - chance
    thr = _t_threshold(data.shape[0] - 1, alpha=alpha, tail=tail)
    t_obs, clusters, pvals, H0 = permutation_cluster_1samp_test(
        data,
        n_permutations=n_perm,
        threshold=thr,
        tail=tail,
        stat_fun=ttest_1samp_no_p,
        out_type="mask",
        seed=seed,
        n_jobs=1,
        verbose=True,
    )
    return t_obs, clusters, pvals, H0, thr


def run_indep_time(
    X1: np.ndarray,
    X2: np.ndarray,
    n_perm: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
):
    """Independent 2-sample cluster test along time (two-tailed)."""
    from mne.stats import permutation_cluster_test, ttest_ind_no_p

    thr = _t_threshold(X1.shape[0] + X2.shape[0] - 2, alpha=alpha, tail=0)
    t_obs, clusters, pvals, H0 = permutation_cluster_test(
        [np.asarray(X1, dtype=np.float64), np.asarray(X2, dtype=np.float64)],
        n_permutations=n_perm,
        threshold=thr,
        tail=0,
        stat_fun=ttest_ind_no_p,
        out_type="mask",
        seed=seed,
        n_jobs=1,
        verbose=True,
    )
    return t_obs, clusters, pvals, H0, thr
