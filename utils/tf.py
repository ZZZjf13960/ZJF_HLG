"""Time-frequency helpers (Morlet / multitaper TFR) for expectation/feedback."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config.paths import (
    FEEDBACK_MARKERS,
    MARK_EXP_NEG,
    MARK_EXP_POS,
)
from utils.erp import event_keys_for_marker

TFR_METHODS = ("morlet", "multitaper")


def default_freqs(fmin: float = 2.0, fmax: float = 30.0, step: float = 1.0) -> np.ndarray:
    return np.arange(fmin, fmax + 1e-9, step)


def default_n_cycles(freqs: np.ndarray) -> np.ndarray:
    """Fewer cycles at low freq, more at high (≈ freqs / 2, min 2)."""
    return np.maximum(freqs / 2.0, 2.0)


def prepare_epochs_tf(
    epochs,
    crop: tuple[float, float] = (-1.0, 4.5),
    sfreq: float = 250.0,
):
    """Crop then resample for TF (no ERP-style baseline on raw signal)."""
    epochs = epochs.copy().crop(tmin=crop[0], tmax=crop[1])
    if epochs.info["sfreq"] != sfreq:
        epochs.resample(sfreq, npad="auto")
    return epochs


def epochs_by_marker(epochs, marker: int):
    keys = event_keys_for_marker(epochs.event_id, marker)
    if not keys:
        return None
    picked = epochs[keys]
    return picked if len(picked) else None


def compute_tfr_power(
    epochs,
    freqs: np.ndarray,
    n_cycles: np.ndarray | None = None,
    n_jobs: int = 1,
    method: str = "morlet",
    time_bandwidth: float = 4.0,
):
    """Single-trial TFR power → EpochsTFR (n_ep, n_ch, n_freq, n_time)."""
    if method not in TFR_METHODS:
        raise ValueError(f"unknown TFR method: {method}")
    if n_cycles is None:
        n_cycles = default_n_cycles(freqs)
    kw = dict(
        method=method,
        freqs=freqs,
        n_cycles=n_cycles,
        use_fft=True,
        average=False,
        n_jobs=n_jobs,
        verbose="ERROR",
    )
    if method == "multitaper":
        kw["time_bandwidth"] = time_bandwidth
    return epochs.compute_tfr(**kw)


def baseline_and_crop_tfr(
    power,
    baseline: tuple[float, float] = (-0.8, -0.2),
    mode: str = "logratio",
    tmin: float = -0.5,
    tmax: float = 3.0,
):
    """Baseline-correct TFR then crop analysis window (in-place copy)."""
    power = power.copy()
    power.apply_baseline(baseline=baseline, mode=mode, verbose="ERROR")
    return power.crop(tmin=tmin, tmax=tmax, include_tmax=True)


def tfr_to_arrays(power) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return power array, times, freqs, ch_names (float32 data)."""
    data = np.asarray(power.data, dtype=np.float32)
    times = np.asarray(power.times, dtype=np.float64)
    freqs = np.asarray(power.freqs, dtype=np.float64)
    ch_names = list(power.ch_names)
    return data, times, freqs, ch_names


def subject_tf_condition(
    epochs,
    marker: int,
    freqs: np.ndarray,
    *,
    crop: tuple[float, float] = (-1.0, 4.5),
    sfreq: float = 250.0,
    baseline: tuple[float, float] = (-0.8, -0.2),
    mode: str = "logratio",
    tmin: float = -0.5,
    tmax: float = 3.0,
    n_jobs: int = 1,
    keep_single: bool = True,
    mean_policy: str = "baseline_then_average",
    method: str = "morlet",
    time_bandwidth: float = 4.0,
) -> dict | None:
    """TF for one marker.

    mean_policy:
      - baseline_then_average: per-trial BL → crop → mean over trials
      - average_then_baseline: trial-average → BL → crop
    method: morlet | multitaper
    """
    if mean_policy not in ("baseline_then_average", "average_then_baseline"):
        raise ValueError(f"unknown mean_policy: {mean_policy}")

    ep = prepare_epochs_tf(epochs, crop=crop, sfreq=sfreq)
    picked = epochs_by_marker(ep, marker)
    if picked is None:
        return None
    power = compute_tfr_power(
        picked, freqs, n_jobs=n_jobs, method=method, time_bandwidth=time_bandwidth
    )
    n_trials = int(power.data.shape[0])

    need_single = keep_single or mean_policy == "baseline_then_average"
    single = times = freqs_out = ch_names = None
    if need_single:
        power_s = baseline_and_crop_tfr(power, baseline=baseline, mode=mode, tmin=tmin, tmax=tmax)
        single, times, freqs_out, ch_names = tfr_to_arrays(power_s)

    if mean_policy == "baseline_then_average":
        mean = single.mean(axis=0)
    else:
        power_m = power.average()
        power_m = baseline_and_crop_tfr(power_m, baseline=baseline, mode=mode, tmin=tmin, tmax=tmax)
        mean, times, freqs_out, ch_names = tfr_to_arrays(power_m)
        if mean.ndim == 4 and mean.shape[0] == 1:
            mean = mean[0]

    if not keep_single:
        single = None

    return {
        "single": single,
        "mean": mean,
        "times": times,
        "freqs": freqs_out,
        "ch_names": ch_names,
        "n_trials": n_trials,
        "marker": int(marker),
        "mean_policy": mean_policy,
        "method": method,
    }


COND_MARKERS = {"pos": MARK_EXP_POS, "neg": MARK_EXP_NEG}

FB_COND_MARKERS = {
    "c188": FEEDBACK_MARKERS[0],
    "c189": FEEDBACK_MARKERS[1],
    "c198": FEEDBACK_MARKERS[2],
    "c199": FEEDBACK_MARKERS[3],
}


def fold_feedback_tf_power(conds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Fold four marker powers into cong/conf and fb_pos/fb_neg.

    Each value shaped (n_subj, n_ch, n_freq, n_time).
    """
    return {
        "cong": 0.5 * (conds["c188"] + conds["c199"]),
        "conf": 0.5 * (conds["c189"] + conds["c198"]),
        "fb_pos": 0.5 * (conds["c188"] + conds["c198"]),
        "fb_neg": 0.5 * (conds["c189"] + conds["c199"]),
    }


def load_subject_avg(avg_dir: Path, group: str, cond: str):
    """Load subject_avg/{group}_{cond}.npz → power (n_subj, n_ch, n_f, n_t)."""
    path = avg_dir / f"{group}_{cond}.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    z = np.load(path, allow_pickle=True)
    return {
        "power": np.asarray(z["power"], dtype=np.float64),
        "times": np.asarray(z["times"], dtype=float),
        "freqs": np.asarray(z["freqs"], dtype=float),
        "ch_names": [str(c) for c in z["ch_names"]],
        "ids": [str(i) for i in z["ids"]],
    }


def tf_to_cluster_X(power: np.ndarray) -> np.ndarray:
    """(n_subj, n_ch, n_freq, n_time) → (n_subj, n_time, n_freq*n_ch) for MNE."""
    # C-order flatten of (n_freq, n_ch) matches combine_adjacency(n_freq, ch_adj)
    return np.ascontiguousarray(power.transpose(0, 3, 2, 1)).reshape(
        power.shape[0], power.shape[3], power.shape[2] * power.shape[1]
    )


def tf_space_adjacency(ch_adjacency, n_freq: int):
    """Sensor × frequency adjacency for flattened last dim of tf_to_cluster_X."""
    from mne.stats import combine_adjacency

    return combine_adjacency(n_freq, ch_adjacency)


def mask_flat_to_tf(mask, n_times: int, n_freq: int, n_chan: int) -> np.ndarray:
    """Cluster mask (n_times, n_freq*n_chan) → (n_times, n_freq, n_chan)."""
    return np.asarray(mask, dtype=bool).reshape(n_times, n_freq, n_chan)


def save_subject_single(path: Path, result: dict, subject_id: str, cond: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        power=result["single"],
        times=result["times"],
        freqs=result["freqs"],
        ch_names=np.array(result["ch_names"], dtype=object),
        n_trials=result["n_trials"],
        subject=subject_id,
        condition=cond,
        marker=result["marker"],
    )
