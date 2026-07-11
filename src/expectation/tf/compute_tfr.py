"""Expectation time-frequency: single-trial + subject-average Morlet power.

Per subject: crop (-1, 4.5) → resample → Morlet TFR (keep trials)
→ single: per-trial baseline → crop (-0.5, 3.0)
→ subject mean: trial-average first → baseline → crop
Saves single-trial NPZs and stacked subject means for group analyses.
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
    default_freqs,
    save_subject_single,
    subject_tf_condition,
)

CROP = (-1.0, 5)
SFREQ = 100.0
BASELINE = (-0.8, -0.2)
BASELINE_MODE = "logratio"
TMIN, TMAX = -0.5, 3.0
N_JOBS = -1


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="1 subject/group smoke test")
    p.add_argument("--n-jobs", type=int, default=N_JOBS)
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
        "TF crop=%s sfreq=%s baseline=%s mode=%s "
        "single=per-trial-baseline mean=avg-then-baseline final=(%s,%s) freqs=%s..%s",
        CROP,
        SFREQ,
        BASELINE,
        BASELINE_MODE,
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
                )
                if res is None:
                    log.warning("%s missing cond %s", sid, cond)
                    ok = False
                    break
                save_subject_single(single_root / g / f"{sid}_{cond}.npz", res, sid, cond)
                subj_means[cond] = res["mean"]
                times, freqs_out, ch_names = res["times"], res["freqs"], res["ch_names"]
                log.info(
                    "%s %s trials=%d single=%s mean=%s",
                    sid,
                    cond,
                    res["n_trials"],
                    res["single"].shape,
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
        baseline_policy_single="per_trial",
        baseline_policy_mean="average_then_baseline",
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
