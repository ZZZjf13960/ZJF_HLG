"""Expectation time-frequency: Morlet / multitaper power (± optional single-trial).

Per subject: crop → resample → TFR → subject mean (policy selectable)
→ optional: also save single-trial NPZs (disk-heavy)

mean_policy:
  baseline_then_average  — per-trial BL, then average (default)
  average_then_baseline  — average trials, then BL

Run:
  python src/expectation/tf/compute_tfr.py
  python src/expectation/tf/compute_tfr.py --method multitaper
  python src/expectation/tf/compute_tfr.py --mean-policy average_then_baseline --save-single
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
    COND_MARKERS,
    TFR_METHODS,
    default_freqs,
    save_subject_single,
    subject_tf_condition,
)

CROP = (-1.0, 5)
SFREQ = 100.0
BASELINE = (-0.4, -0.1)
BASELINE_MODE = "logratio"
TMIN, TMAX = -0.5, 3.0
N_JOBS = -1
TIME_BANDWIDTH = 4.0
MEAN_POLICIES = ("baseline_then_average", "average_then_baseline")


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="1 subject/group smoke test")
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
        help="How subject_avg is formed (default: baseline_then_average)",
    )
    p.add_argument(
        "--method",
        choices=TFR_METHODS,
        default="morlet",
        help="TFR method: morlet | multitaper (default: morlet)",
    )
    p.add_argument(
        "--time-bandwidth",
        type=float,
        default=TIME_BANDWIDTH,
        help="Multitaper time_bandwidth (ignored for morlet; default: 4.0)",
    )
    return p.parse_args()


def _setup_log(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("expectation.tf.compute")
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
    dirs = ensure_stage_dirs("expectation", "tf")
    log = _setup_log(dirs["logs"])
    out = dirs["results"]
    single_root = out / "single"
    freqs = default_freqs(2.0, 30.0, 1.0)

    log.info(
        "TF method=%s time_bw=%s crop=%s sfreq=%s baseline=%s mode=%s "
        "save_single=%s mean_policy=%s final=(%s,%s) freqs=%s..%s",
        args.method,
        args.time_bandwidth,
        CROP,
        SFREQ,
        BASELINE,
        BASELINE_MODE,
        args.save_single,
        args.mean_policy,
        TMIN,
        TMAX,
        freqs[0],
        freqs[-1],
    )

    stack: dict[str, dict[str, list]] = {g: {c: [] for c in COND_MARKERS} for g in GROUPS}
    ids: dict[str, list[str]] = {g: [] for g in GROUPS}
    times = freqs_out = ch_names = None

    for g in GROUPS:
        paths = list_subjects("expectation", g)
        if args.quick:
            paths = paths[:1]
        log.info("%s: %d files", g, len(paths))
        for path in paths:
            sid = path.stem
            try:
                epochs = load_epochs(path)
            except Exception as e:
                log.warning("skip load %s: %s", sid, e)
                continue
            ok = True
            subj_means = {}
            for cond, marker in COND_MARKERS.items():
                res = subject_tf_condition(
                    epochs,
                    marker,
                    freqs,
                    crop=CROP,
                    sfreq=SFREQ,
                    baseline=BASELINE,
                    mode=BASELINE_MODE,
                    tmin=TMIN,
                    tmax=TMAX,
                    n_jobs=args.n_jobs,
                    keep_single=args.save_single,
                    mean_policy=args.mean_policy,
                    method=args.method,
                    time_bandwidth=args.time_bandwidth,
                )
                if res is None:
                    log.warning("%s missing cond %s", sid, cond)
                    ok = False
                    break
                if args.save_single:
                    save_subject_single(single_root / g / f"{sid}_{cond}.npz", res, sid, cond)
                subj_means[cond] = res["mean"]
                times, freqs_out, ch_names = res["times"], res["freqs"], res["ch_names"]
                shape_s = None if res["single"] is None else res["single"].shape
                log.info(
                    "%s %s trials=%d single=%s mean=%s",
                    sid,
                    cond,
                    res["n_trials"],
                    shape_s,
                    res["mean"].shape,
                )
            if not ok:
                continue
            ids[g].append(sid)
            for cond in COND_MARKERS:
                stack[g][cond].append(subj_means[cond])

    avg_dir = out / "subject_avg"
    avg_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "meta.npz",
        times=times,
        freqs=freqs_out,
        ch_names=np.array(ch_names, dtype=object),
        crop=np.array(CROP),
        baseline=np.array(BASELINE),
        baseline_mode=BASELINE_MODE,
        tmin=TMIN,
        tmax=TMAX,
        sfreq=SFREQ,
        method=args.method,
        time_bandwidth=args.time_bandwidth,
        save_single=args.save_single,
        baseline_policy_single="per_trial",
        baseline_policy_mean=args.mean_policy,
        mdd_ids=np.array(ids["MDD"], dtype=object),
        hc_ids=np.array(ids["HC"], dtype=object),
    )
    for g in GROUPS:
        for cond in COND_MARKERS:
            arr = np.stack(stack[g][cond], axis=0).astype(np.float32)
            np.savez_compressed(
                avg_dir / f"{g}_{cond}.npz",
                power=arr,
                ids=np.array(ids[g], dtype=object),
                times=times,
                freqs=freqs_out,
                ch_names=np.array(ch_names, dtype=object),
            )
            log.info("stacked %s %s %s", g, cond, arr.shape)
    log.info("done → %s", out)


if __name__ == "__main__":
    main()
