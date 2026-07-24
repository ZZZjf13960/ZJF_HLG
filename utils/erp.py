"""ERP helpers: baseline, resample, condition averages, channel adjacency."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config.paths import FEEDBACK_MARKERS, MARK_EXP_NEG, MARK_EXP_POS

# Feedback condition keys aligned with FEEDBACK_MARKERS order
FB_COND_KEYS = ("c188", "c189", "c198", "c199")


def event_keys_for_marker(event_id: dict, marker: int) -> list[str]:
    """Return EEGLAB event_id keys whose slash-path contains the marker code."""
    code = str(int(marker))
    return [k for k in event_id if code in k.split("/")]


def prepare_epochs(
    epochs,
    baseline: tuple[float, float] = (-0.5, 0.0),
    sfreq: float = 250.0,
    tmin: float | None = 0.0,
    tmax: float | None = 1.0,
):
    """Baseline-correct, resample, then crop to analysis window."""
    epochs = epochs.copy()
    epochs.apply_baseline(baseline)
    if epochs.info["sfreq"] != sfreq:
        epochs.resample(sfreq, npad="auto")
    if tmin is not None or tmax is not None:
        epochs.crop(
            tmin=epochs.tmin if tmin is None else tmin,
            tmax=epochs.tmax if tmax is None else tmax,
        )
    return epochs


def condition_evoked(epochs, marker: int):
    """Average epochs whose event key contains `marker`; return Evoked or None."""
    keys = event_keys_for_marker(epochs.event_id, marker)
    if not keys:
        return None
    picked = epochs[keys]
    if len(picked) == 0:
        return None
    return picked.average()


def subject_condition_data(
    epochs,
    markers: tuple[int, int] = (MARK_EXP_POS, MARK_EXP_NEG),
    baseline: tuple[float, float] = (-0.5, 0.0),
    sfreq: float = 250.0,
    tmin: float = 0.0,
    tmax: float = 1.0,
) -> dict[str, np.ndarray] | None:
    """Return dict pos/neg arrays shaped (n_channels, n_times), or None if missing."""
    epochs = prepare_epochs(epochs, baseline=baseline, sfreq=sfreq, tmin=tmin, tmax=tmax)
    out = {}
    labels = ("pos", "neg")
    for lab, mk in zip(labels, markers):
        evk = condition_evoked(epochs, mk)
        if evk is None:
            return None
        out[lab] = evk.get_data()  # (n_chan, n_times)
    out["times"] = epochs.times.copy()
    out["ch_names"] = list(epochs.ch_names)
    return out


def subject_single_trial_data(
    epochs,
    markers: tuple[int, int] = (MARK_EXP_POS, MARK_EXP_NEG),
    baseline: tuple[float, float] = (-0.2, 0.0),
    sfreq: float = 200.0,
    tmin: float = -0.2,
    tmax: float = 2.5,
    min_trials: int = 10,
) -> dict[str, np.ndarray] | None:
    """Return pos/neg single-trial arrays (n_trials, n_ch, n_times), or None if sparse."""
    epochs = prepare_epochs(epochs, baseline=baseline, sfreq=sfreq, tmin=tmin, tmax=tmax)
    out: dict[str, np.ndarray] = {}
    for lab, mk in zip(("pos", "neg"), markers):
        keys = event_keys_for_marker(epochs.event_id, mk)
        if not keys:
            return None
        picked = epochs[keys]
        if len(picked) < min_trials:
            return None
        out[lab] = picked.get_data(copy=False)  # (n_trials, n_ch, n_times)
    out["times"] = epochs.times.copy()
    out["ch_names"] = list(epochs.ch_names)
    out["n_pos"] = np.array(out["pos"].shape[0])
    out["n_neg"] = np.array(out["neg"].shape[0])
    return out


def subject_feedback_valence_trials(
    epochs,
    markers: tuple[int, int, int, int] = FEEDBACK_MARKERS,
    baseline: tuple[float, float] = (-0.2, 0.0),
    sfreq: float = 200.0,
    tmin: float = -0.2,
    tmax: float = 2.5,
    min_trials: int = 10,
) -> dict[str, np.ndarray] | None:
    """Pool feedback markers into fb_pos (188+198) vs fb_neg (189+199) trials."""
    epochs = prepare_epochs(epochs, baseline=baseline, sfreq=sfreq, tmin=tmin, tmax=tmax)
    by_mk: dict[str, np.ndarray] = {}
    for lab, mk in zip(FB_COND_KEYS, markers):
        keys = event_keys_for_marker(epochs.event_id, mk)
        if not keys:
            return None
        picked = epochs[keys]
        if len(picked) == 0:
            return None
        by_mk[lab] = picked.get_data(copy=False)
    pos = np.concatenate([by_mk["c188"], by_mk["c198"]], axis=0)
    neg = np.concatenate([by_mk["c189"], by_mk["c199"]], axis=0)
    if pos.shape[0] < min_trials or neg.shape[0] < min_trials:
        return None
    return {
        "pos": pos,
        "neg": neg,
        "times": epochs.times.copy(),
        "ch_names": list(epochs.ch_names),
        "n_pos": np.array(pos.shape[0]),
        "n_neg": np.array(neg.shape[0]),
        "n_c188": np.array(by_mk["c188"].shape[0]),
        "n_c189": np.array(by_mk["c189"].shape[0]),
        "n_c198": np.array(by_mk["c198"].shape[0]),
        "n_c199": np.array(by_mk["c199"].shape[0]),
    }


def subject_feedback_congruency_trials(
    epochs,
    markers: tuple[int, int, int, int] = FEEDBACK_MARKERS,
    baseline: tuple[float, float] = (-0.2, 0.0),
    sfreq: float = 200.0,
    tmin: float = -0.2,
    tmax: float = 2.5,
    min_trials: int = 10,
) -> dict[str, np.ndarray] | None:
    """Pool feedback markers into cong (188+199) vs conf (189+198) trials.

    Returns cong/conf arrays (n_trials, n_ch, n_times), or None if any raw
    marker is missing or pooled class has fewer than ``min_trials``.
    """
    epochs = prepare_epochs(epochs, baseline=baseline, sfreq=sfreq, tmin=tmin, tmax=tmax)
    by_mk: dict[str, np.ndarray] = {}
    for lab, mk in zip(FB_COND_KEYS, markers):
        keys = event_keys_for_marker(epochs.event_id, mk)
        if not keys:
            return None
        picked = epochs[keys]
        if len(picked) == 0:
            return None
        by_mk[lab] = picked.get_data(copy=False)
    cong = np.concatenate([by_mk["c188"], by_mk["c199"]], axis=0)
    conf = np.concatenate([by_mk["c189"], by_mk["c198"]], axis=0)
    if cong.shape[0] < min_trials or conf.shape[0] < min_trials:
        return None
    return {
        "cong": cong,
        "conf": conf,
        "times": epochs.times.copy(),
        "ch_names": list(epochs.ch_names),
        "n_cong": np.array(cong.shape[0]),
        "n_conf": np.array(conf.shape[0]),
        "n_c188": np.array(by_mk["c188"].shape[0]),
        "n_c189": np.array(by_mk["c189"].shape[0]),
        "n_c198": np.array(by_mk["c198"].shape[0]),
        "n_c199": np.array(by_mk["c199"].shape[0]),
    }


def _attach_1020_positions(info, ch_names: list[str] | None = None):
    """Write standard_1020 locs into info (set_montage crashes on this machine)."""
    import mne
    from mne.io.constants import FIFF

    ch_names = list(ch_names or info["ch_names"])
    montage = mne.channels.make_standard_montage("standard_1020")
    pos = montage.get_positions()["ch_pos"]
    std = {c.lower(): c for c in pos}
    dig = []
    for i, ch in enumerate(ch_names):
        key = std.get(ch.lower())
        if key is None:
            raise KeyError(f"Channel {ch!r} not in standard_1020")
        xyz = np.asarray(pos[key], dtype=np.float64)
        dig.append(
            {
                "kind": FIFF.FIFFV_POINT_EEG,
                "ident": i + 1,
                "r": xyz,
                "coord_frame": FIFF.FIFFV_COORD_HEAD,
            }
        )
        info["chs"][i]["loc"][:3] = xyz
        info["chs"][i]["coord_frame"] = FIFF.FIFFV_COORD_HEAD
    with info._unlock():
        info["dig"] = dig
    return info


def channel_adjacency_from_info(info, ch_type: str = "eeg"):
    """adjacency, ch_names = mne.channels.find_ch_adjacency(info, ch_type).

    Use ch_type='eeg' for this project (EEG data). 'grad' is MEG-only and will fail.
    """
    import mne

    info = info.copy()
    # Harmonize channel name case to standard_1020
    montage = mne.channels.make_standard_montage("standard_1020")
    std = {c.lower(): c for c in montage.ch_names}
    rename = {ch: std[ch.lower()] for ch in info["ch_names"] if ch.lower() in std}
    if rename:
        mne.rename_channels(info, rename, verbose="ERROR")
    _attach_1020_positions(info)
    adjacency, ch_names = mne.channels.find_ch_adjacency(info, ch_type)
    return adjacency, list(ch_names)


def channel_adjacency_from_subject(path: Path | str, ch_type: str = "eeg"):
    """Build adjacency from a single subject's Epochs.info."""
    from utils.io import load_epochs

    epochs = load_epochs(path)
    return channel_adjacency_from_info(epochs.info, ch_type=ch_type)


def stack_group(
    subject_paths: list[Path],
    load_fn,
    **prep_kw,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Load subjects → (pos, neg) arrays (n_subj, n_times, n_chan), times, ch, ids."""
    pos_list, neg_list, ids = [], [], []
    times, ch_names = None, None
    for path in subject_paths:
        epochs = load_fn(path)
        data = subject_condition_data(epochs, **prep_kw)
        if data is None:
            continue
        # store as (n_times, n_chan) for MNE cluster tests
        pos_list.append(data["pos"].T)
        neg_list.append(data["neg"].T)
        ids.append(path.stem)
        times = data["times"]
        ch_names = data["ch_names"]
    if not pos_list:
        raise RuntimeError("No subjects with both pos and neg conditions")
    return (
        np.stack(pos_list),
        np.stack(neg_list),
        times,
        ch_names,
        ids,
    )


def subject_feedback_condition_data(
    epochs,
    markers: tuple[int, int, int, int] = FEEDBACK_MARKERS,
    baseline: tuple[float, float] = (-0.2, 0.0),
    sfreq: float = 200.0,
    tmin: float = -0.2,
    tmax: float = 2.5,
) -> dict[str, np.ndarray] | None:
    """Return c188/c189/c198/c199 arrays (n_channels, n_times), or None if missing."""
    epochs = prepare_epochs(epochs, baseline=baseline, sfreq=sfreq, tmin=tmin, tmax=tmax)
    out: dict[str, np.ndarray] = {}
    for lab, mk in zip(FB_COND_KEYS, markers):
        evk = condition_evoked(epochs, mk)
        if evk is None:
            return None
        out[lab] = evk.get_data()  # (n_chan, n_times)
    out["times"] = epochs.times.copy()
    out["ch_names"] = list(epochs.ch_names)
    return out


def _feedback_trial_counts(epochs, markers: tuple[int, ...] = FEEDBACK_MARKERS) -> dict[str, int]:
    """Return trial count per FB_COND_KEYS."""
    out: dict[str, int] = {}
    for lab, mk in zip(FB_COND_KEYS, markers):
        keys = event_keys_for_marker(epochs.event_id, mk)
        out[lab] = len(epochs[keys]) if keys else 0
    return out


def _missing_feedback_conds(epochs, markers: tuple[int, ...] = FEEDBACK_MARKERS) -> list[str]:
    """Return FB_COND_KEYS that have no trials in epochs."""
    return [lab for lab, n in _feedback_trial_counts(epochs, markers).items() if n == 0]


def stack_group_feedback(
    subject_paths: list[Path],
    load_fn,
    log=None,
    **prep_kw,
) -> tuple[dict[str, np.ndarray], np.ndarray, list[str], list[str]]:
    """Load feedback subjects → conds dict (n_subj, n_times, n_chan), times, ch, ids.

    Subjects missing any of the four conditions are skipped (optional `log` warns).
    """
    lists: dict[str, list] = {k: [] for k in FB_COND_KEYS}
    ids: list[str] = []
    times, ch_names = None, None
    for path in subject_paths:
        sid = path.stem
        epochs = load_fn(path)
        data = subject_feedback_condition_data(epochs, **prep_kw)
        if data is None:
            if log is not None:
                miss = _missing_feedback_conds(epochs)
                log.warning(
                    "%s missing cond %s",
                    sid,
                    ",".join(miss) if miss else "?",
                )
            continue
        ntr = _feedback_trial_counts(epochs)
        for k in FB_COND_KEYS:
            lists[k].append(data[k].T)  # (n_times, n_chan)
            if log is not None:
                log.info("%s %s trials=%d erp=%s", sid, k, ntr[k], data[k].shape)
        ids.append(sid)
        times = data["times"]
        ch_names = data["ch_names"]
    if not ids:
        raise RuntimeError("No subjects with all four feedback conditions")
    conds = {k: np.stack(lists[k]) for k in FB_COND_KEYS}
    return conds, times, ch_names, ids
