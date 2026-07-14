"""Feedback time-frequency: Morlet / multitaper power (± optional single-trial).

Four markers (188/189/198/199). Per subject: crop → resample → TFR → mean.
Params match expectation TF except crop=(-2, 6).

Run:
  python src/feedback/tf/compute_tfr.py
  python src/feedback/tf/compute_tfr.py --quick
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.paths import GROUPS, ensure_stage_dirs  # noqa: E402
from utils.io import list_subjects, load_epochs  # noqa: E402
from utils.tf import (  # noqa: E402
    FB_COND_MARKERS,
    TFR_METHODS,
    default_freqs,
    save_subject_single,
    subject_tf_condition,
)

CROP = (-2.0, 3.5)
SFREQ = 100.0
BASELINE = (-0.4, -0.1)
BASELINE_MODE = "logratio"
TMIN, TMAX = -0.5, 2.5
N_JOBS = -1
TIME_BANDWIDTH = 4.0
MEAN_POLICIES = ("baseline_then_average", "average_then_baseline")
# MDD003 last epoch is all-zero (corrupt trailing segment in .set)
DROP_LAST_EPOCH = {"MDD003"}


def _drop_last_epoch_if_needed(epochs, sid: str, log: logging.Logger):
    if sid not in DROP_LAST_EPOCH or len(epochs) == 0:
        return epochs
    log.warning("%s: drop last epoch (all-zero trailing segment) %d → %d", sid, len(epochs), len(epochs) - 1)
    return epochs[:-1]


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="2 subjects/group smoke test")
    p.add_argument("--n-jobs", type=int, default=N_JOBS)
    p.add_argument(
        "--save-single",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save per-trial TFR NPZs under results/.../single/ (default: off)",
    )
    p.add_argument(
        "--mean-policy",
        choices=MEAN_POLICIES,
        default="baseline_then_average",
    )
    p.add_argument("--method", choices=TFR_METHODS, default="morlet")
    p.add_argument("--time-bandwidth", type=float, default=TIME_BANDWIDTH)
    return p.parse_args()


def _setup_log(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("feedback.tf.compute")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (
        logging.FileHandler(log_dir / "compute_tfr.log", encoding="utf-8"),
        logging.StreamHandler(),
    ):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def main() -> None:
    args = _parse_args()
    dirs = ensure_stage_dirs("feedback", "tf")
    log = _setup_log(dirs["logs"])
    out = dirs["results"]
    single_root = out / "single"
    freqs = default_freqs(2.0, 30.0, 1.0)

    log.info(
        "TF method=%s crop=%s sfreq=%s baseline=%s mode=%s final=(%s,%s) freqs=%s..%s",
        args.method, CROP, SFREQ, BASELINE, BASELINE_MODE, TMIN, TMAX, freqs[0], freqs[-1],
    )

    stack: dict[str, dict[str, list]] = {g: {c: [] for c in FB_COND_MARKERS} for g in GROUPS}
    ids: dict[str, list[str]] = {g: [] for g in GROUPS}
    times = freqs_out = ch_names = None

    for g in GROUPS:
        paths = list_subjects("feedback", g)
        if args.quick:
            paths = paths[:2]
        log.info("%s: %d files", g, len(paths))
        for path in paths:
            sid = path.stem
            try:
                epochs = load_epochs(path)
            except Exception as e:
                log.warning("skip load %s: %s", sid, e)
                continue
            epochs = _drop_last_epoch_if_needed(epochs, sid, log)
            ok = True
            subj_means = {}
            for cond, marker in FB_COND_MARKERS.items():
                res = subject_tf_condition(
                    epochs, marker, freqs,
                    crop=CROP, sfreq=SFREQ, baseline=BASELINE, mode=BASELINE_MODE,
                    tmin=TMIN, tmax=TMAX, n_jobs=args.n_jobs,
                    keep_single=args.save_single, mean_policy=args.mean_policy,
                    method=args.method, time_bandwidth=args.time_bandwidth,
                )
                if res is None:
                    log.warning("%s missing cond %s", sid, cond)
                    ok = False
                    break
                if np.isnan(res["mean"]).any():
                    log.warning("%s NaN in cond %s — skip subject", sid, cond)
                    ok = False
                    break
                if args.save_single:
                    save_subject_single(single_root / g / f"{sid}_{cond}.npz", res, sid, cond)
                subj_means[cond] = res["mean"]
                times, freqs_out, ch_names = res["times"], res["freqs"], res["ch_names"]
                log.info("%s %s trials=%d mean=%s", sid, cond, res["n_trials"], res["mean"].shape)
            if not ok:
                continue
            ids[g].append(sid)
            for cond in FB_COND_MARKERS:
                stack[g][cond].append(subj_means[cond])
        log.info("%s kept %d / %d subjects (all 4 conditions, no NaN)", g, len(ids[g]), len(paths))

    avg_dir = out / "subject_avg"
    avg_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "meta.npz",
        times=times, freqs=freqs_out,
        ch_names=np.array(ch_names, dtype=object),
        crop=np.array(CROP), baseline=np.array(BASELINE),
        baseline_mode=BASELINE_MODE, tmin=TMIN, tmax=TMAX, sfreq=SFREQ,
        method=args.method, time_bandwidth=args.time_bandwidth,
        save_single=args.save_single, baseline_policy_mean=args.mean_policy,
        mdd_ids=np.array(ids["MDD"], dtype=object),
        hc_ids=np.array(ids["HC"], dtype=object),
    )
    for g in GROUPS:
        for cond in FB_COND_MARKERS:
            arr = np.stack(stack[g][cond], axis=0).astype(np.float32)
            np.savez_compressed(
                avg_dir / f"{g}_{cond}.npz",
                power=arr, ids=np.array(ids[g], dtype=object),
                times=times, freqs=freqs_out,
                ch_names=np.array(ch_names, dtype=object),
            )
            log.info("stacked %s %s %s", g, cond, arr.shape)
    log.info("done → %s", out)


if __name__ == "__main__":
    main()
