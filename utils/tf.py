"""Time-frequency helpers (Morlet TFR) for expectation/feedback stages."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config.paths import MARK_EXP_NEG, MARK_EXP_POS
from utils.erp import event_keys_for_marker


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


def scale_epochs_v_to_uv(epochs):
    """In-place scale Epochs from V → µV (×1e6) before TFR."""
    epochs = epochs.copy()
    epochs.apply_function(lambda x: x * 1e6, channel_wise=False, verbose="ERROR")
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
):
    """Single-trial Morlet power → EpochsTFR (n_ep, n_ch, n_freq, n_time)."""
    if n_cycles is None:
        n_cycles = default_n_cycles(freqs)
    return epochs.compute_tfr(
        method="morlet",
        freqs=freqs,
        n_cycles=n_cycles,
        use_fft=True,
        average=False,
        n_jobs=n_jobs,
        verbose="ERROR",
    )


def baseline_and_crop_tfr(
    power,
    baseline: tuple[float, float] = (-0.8, -0.2),
    mode: str = "logratio",
    tmin: float = -0.5,
    tmax: float = 3.0,
):
    """Baseline-correct TFR then crop analysis window."""
    power.apply_baseline(baseline=baseline, mode=mode, verbose="ERROR")
    return power.crop(tmin=tmin, tmax=tmax, include_tmax=True)


def tfr_to_arrays(power) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return power (n_ep, n_ch, n_freq, n_time), times, freqs, ch_names as float32."""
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
) -> dict | None:
    """Full TF pipeline for one marker; returns single-trial + trial-mean arrays.

    Signal is scaled V→µV before Morlet, so raw power is in µV².
    With logratio baseline the corrected values remain dimensionless
    (scale cancels); absolute/pre-baseline power uses µV².
    """
    ep = prepare_epochs_tf(epochs, crop=crop, sfreq=sfreq)
    ep = scale_epochs_v_to_uv(ep)
    picked = epochs_by_marker(ep, marker)
    if picked is None:
        return None
    power = compute_tfr_power(picked, freqs, n_jobs=n_jobs)
    power = baseline_and_crop_tfr(power, baseline=baseline, mode=mode, tmin=tmin, tmax=tmax)
    data, times, freqs_out, ch_names = tfr_to_arrays(power)
    return {
        "single": data,  # (n_trials, n_ch, n_freq, n_time)
        "mean": data.mean(axis=0),  # (n_ch, n_freq, n_time)
        "times": times,
        "freqs": freqs_out,
        "ch_names": ch_names,
        "n_trials": int(data.shape[0]),
        "marker": int(marker),
    }


COND_MARKERS = {"pos": MARK_EXP_POS, "neg": MARK_EXP_NEG}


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
