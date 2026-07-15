"""State-space trajectory helpers: centroids, z-score, distance, speed, group PCA."""

from __future__ import annotations

import numpy as np


def trial_mean_centroids(
    pos: np.ndarray,
    neg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Trial-mean condition centroids.

    Parameters
    ----------
    pos, neg : (n_trials, n_ch, n_times)

    Returns
    -------
    mu_pos, mu_neg : (n_ch, n_times)
    """
    return pos.mean(axis=0), neg.mean(axis=0)


def zscore_subject_pattern(
    mu_pos: np.ndarray,
    mu_neg: np.ndarray,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel z-score across condition × time for one subject."""
    stacked = np.concatenate([mu_pos, mu_neg], axis=1)  # (n_ch, 2*n_times)
    mu = stacked.mean(axis=1, keepdims=True)
    sd = stacked.std(axis=1, keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)
    z_pos = (mu_pos - mu) / sd
    z_neg = (mu_neg - mu) / sd
    return z_pos, z_neg


def condition_distance(z_pos: np.ndarray, z_neg: np.ndarray) -> np.ndarray:
    """Euclidean distance between condition centroids at each time point."""
    diff = z_pos - z_neg
    return np.linalg.norm(diff, axis=0)


def trajectory_speed(z_mu: np.ndarray, sfreq: float) -> np.ndarray:
    """Speed of centroid path in channel space (units / s).

    Parameters
    ----------
    z_mu : (n_ch, n_times)
    """
    if z_mu.shape[1] < 2:
        return np.zeros(z_mu.shape[1], dtype=np.float64)
    diff = np.diff(z_mu, axis=1)
    speed = np.linalg.norm(diff, axis=0) * float(sfreq)
    return np.concatenate([[speed[0]], speed])


def baseline_mean(
    curve: np.ndarray,
    times: np.ndarray,
    tmin: float,
    tmax: float,
) -> float:
    """Mean of ``curve`` over times in [tmin, tmax]."""
    mask = (times >= tmin) & (times <= tmax)
    if not np.any(mask):
        raise ValueError(f"No time points in baseline window [{tmin}, {tmax}]")
    return float(np.mean(curve[mask]))


def subtract_baseline(
    curve: np.ndarray,
    times: np.ndarray,
    tmin: float,
    tmax: float,
) -> np.ndarray:
    """Subject-level baseline correction."""
    return curve - baseline_mean(curve, times, tmin, tmax)


def _stack_subject_patterns(
    z_pos: np.ndarray,
    z_neg: np.ndarray,
) -> np.ndarray:
    """Stack pos/neg time points → (2*n_times, n_ch)."""
    return np.concatenate([z_pos.T, z_neg.T], axis=0)


def fit_group_pca(
    z_pos_list: list[np.ndarray],
    z_neg_list: list[np.ndarray],
    n_components: int = 2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit PCA on all subjects' z-scored condition patterns (NumPy SVD).

    Returns
    -------
    components_ : (n_components, n_ch)
    explained_variance_ratio_ : (n_components,)
    """
    del seed  # kept for API stability with sklearn-based callers
    rows = [_stack_subject_patterns(zp, zn) for zp, zn in zip(z_pos_list, z_neg_list)]
    X = np.concatenate(rows, axis=0).astype(np.float64, copy=False)
    X = X - X.mean(axis=0, keepdims=True)
    n_components = min(n_components, X.shape[0], X.shape[1])
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    components = vt[:n_components].copy()
    var = (s**2) / max(X.shape[0] - 1, 1)
    total = float(var.sum())
    evr = var[:n_components] / total if total > 0 else np.zeros(n_components)
    return components, evr.astype(np.float64)


def project_trajectory(
    z_mu: np.ndarray,
    components: np.ndarray,
) -> np.ndarray:
    """Project (n_ch, n_times) centroid onto PCA axes → (n_times, n_components)."""
    return z_mu.T @ components.T


def subject_trajectory_metrics(
    pos: np.ndarray,
    neg: np.ndarray,
    sfreq: float,
) -> dict[str, np.ndarray]:
    """Compute per-subject centroid, distance, and speed metrics."""
    mu_pos, mu_neg = trial_mean_centroids(pos, neg)
    z_pos, z_neg = zscore_subject_pattern(mu_pos, mu_neg)
    d = condition_distance(z_pos, z_neg)
    s_pos = trajectory_speed(z_pos, sfreq)
    s_neg = trajectory_speed(z_neg, sfreq)
    return {
        "mu_pos": mu_pos,
        "mu_neg": mu_neg,
        "z_pos": z_pos,
        "z_neg": z_neg,
        "d": d,
        "s_pos": s_pos,
        "s_neg": s_neg,
    }


def gaussian_smooth_1d(
    curve: np.ndarray,
    sfreq: float,
    sigma_ms: float = 10.0,
) -> np.ndarray:
    """Optional 1D Gaussian smooth for plotting (sigma in ms)."""
    from scipy.ndimage import gaussian_filter1d

    sigma_samples = max(sigma_ms / 1000.0 * sfreq, 0.5)
    return gaussian_filter1d(np.asarray(curve, dtype=np.float64), sigma=sigma_samples)
