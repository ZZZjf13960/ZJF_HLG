"""Expectation classifier evidence: OOF decision values (compute only).

Per subject: baseline → resample → crop → trial-wise CV with bootstrap training
→ decision_function on raw hold-out trials → ev_pos / ev_neg / sep(t).
Group-level time-cluster tests vs 0 and MDD vs HC.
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
from utils.erp import subject_single_trial_data  # noqa: E402
from utils.io import list_subjects, load_epochs  # noqa: E402
from utils.mvpa import (  # noqa: E402
    pack_clusters,
    run_1samp_time,
    run_indep_time,
    run_subject_evidence,
    save_cluster,
)

BASELINE = (-0.2, 0.0)
SFREQ = 200.0
TMIN, TMAX = -0.2, 2.5
N_PERM = 5000
SEED = 42
ALPHA = 0.05


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="2 subj/group, 50 perms")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--n-pseudo", type=int, default=100)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--min-trials", type=int, default=10)
    p.add_argument("--n-jobs", type=int, default=20)
    p.add_argument("--n-perm", type=int, default=N_PERM)
    return p.parse_args()


def _setup_log(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("expectation.evidence.compute")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_dir / "compute_evidence.log", encoding="utf-8")
    sh = logging.StreamHandler()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _evidence_group(paths, prep, decode_kw, log, group: str):
    ev_pos, ev_neg, sep, ids, skipped = [], [], [], [], []
    times, ch_names = None, None
    for path in paths:
        epochs = load_epochs(path)
        data = subject_single_trial_data(epochs, **prep)
        if data is None:
            skipped.append(path.stem)
            log.info("%s skip %s (missing/sparse trials)", group, path.stem)
            continue
        ev = run_subject_evidence(data["pos"], data["neg"], **decode_kw)
        ev_pos.append(ev["ev_pos"])
        ev_neg.append(ev["ev_neg"])
        sep.append(ev["sep"])
        ids.append(path.stem)
        times = data["times"]
        ch_names = data["ch_names"]
        log.info(
            "%s %s n_pos=%s n_neg=%s mean_sep=%.3f",
            group,
            path.stem,
            int(data["n_pos"]),
            int(data["n_neg"]),
            float(ev["sep"].mean()),
        )
    if not ev_pos:
        raise RuntimeError(f"No usable subjects in {group}")
    return (
        np.stack(ev_pos),
        np.stack(ev_neg),
        np.stack(sep),
        ids,
        skipped,
        times,
        ch_names,
    )


def main() -> None:
    args = _parse_args()
    n_perm = 50 if args.quick else args.n_perm
    max_subj = 2 if args.quick else None

    dirs = ensure_stage_dirs("expectation", "evidence")
    log = _setup_log(dirs["logs"])
    out = dirs["results"]
    prep = dict(
        baseline=BASELINE,
        sfreq=SFREQ,
        tmin=TMIN,
        tmax=TMAX,
        min_trials=args.min_trials,
    )
    decode_kw = dict(
        k=args.k,
        n_pseudo=args.n_pseudo,
        n_splits=args.n_splits,
        seed=SEED,
        n_jobs=args.n_jobs,
    )
    log.info("params prep=%s decode=%s n_perm=%s quick=%s", prep, decode_kw, n_perm, args.quick)

    data = {}
    skipped_all = {}
    times, ch_names = None, None
    for g in GROUPS:
        paths = list_subjects("expectation", g)
        if max_subj is not None:
            paths = paths[:max_subj]
        log.info("%s: %d files", g, len(paths))
        ep, en, sp, ids, skipped, times, ch_names = _evidence_group(
            paths, prep, decode_kw, log, g
        )
        data[g] = dict(ev_pos=ep, ev_neg=en, sep=sp, ids=ids)
        skipped_all[g] = skipped
        log.info("%s kept %d skipped %d", g, len(ids), len(skipped))

    np.savez_compressed(
        out / "subject_evidence.npz",
        mdd_ev_pos=data["MDD"]["ev_pos"],
        mdd_ev_neg=data["MDD"]["ev_neg"],
        mdd_sep=data["MDD"]["sep"],
        hc_ev_pos=data["HC"]["ev_pos"],
        hc_ev_neg=data["HC"]["ev_neg"],
        hc_sep=data["HC"]["sep"],
        times=times,
        ch_names=np.array(ch_names, dtype=object),
        mdd_ids=np.array(data["MDD"]["ids"], dtype=object),
        hc_ids=np.array(data["HC"]["ids"], dtype=object),
    )
    np.savez_compressed(
        out / "meta.npz",
        times=times,
        ch_names=np.array(ch_names, dtype=object),
        baseline=np.array(BASELINE),
        sfreq=SFREQ,
        tmin=TMIN,
        tmax=TMAX,
        k=args.k,
        n_pseudo=args.n_pseudo,
        n_splits=args.n_splits,
        min_trials=args.min_trials,
        n_perm=n_perm,
        seed=SEED,
        alpha=ALPHA,
        scoring="decision_function",
        train="bootstrap_pseudo",
        test="raw_oof",
        mdd_ids=np.array(data["MDD"]["ids"], dtype=object),
        hc_ids=np.array(data["HC"]["ids"], dtype=object),
        mdd_skipped=np.array(skipped_all["MDD"], dtype=object),
        hc_skipped=np.array(skipped_all["HC"], dtype=object),
    )

    for g in GROUPS:
        X = data[g]["sep"]
        log.info("cluster 1samp %s sep vs 0 n=%d", g, X.shape[0])
        t_obs, clusters, pvals, H0, thr = run_1samp_time(
            X, chance=0.0, tail=1, n_perm=n_perm, seed=SEED, alpha=ALPHA
        )
        masks, ps = pack_clusters(clusters, pvals)
        sig = save_cluster(
            out / f"cluster_{g}_sep_vs0.npz",
            t_obs,
            masks,
            ps,
            thr,
            n_subjects=X.shape[0],
            chance=0.0,
            tail=1,
        )
        log.info("%s sep vs 0: thr=%.3f, %d clusters, %d p<%.2f", g, thr, len(ps), sig, ALPHA)

    for metric, key in (("sep", "sep"), ("ev_pos", "ev_pos"), ("ev_neg", "ev_neg")):
        log.info("cluster indep group %s MDD vs HC", metric)
        t_obs, clusters, pvals, H0, thr = run_indep_time(
            data["MDD"][key],
            data["HC"][key],
            n_perm=n_perm,
            seed=SEED,
            alpha=ALPHA,
        )
        masks, ps = pack_clusters(clusters, pvals)
        sig = save_cluster(
            out / f"cluster_group_{metric}.npz",
            t_obs,
            masks,
            ps,
            thr,
            n_mdd=data["MDD"][key].shape[0],
            n_hc=data["HC"][key].shape[0],
            tail=0,
        )
        log.info("group_%s: thr=%.3f, %d clusters, %d p<%.2f", metric, thr, len(ps), sig, ALPHA)

    log.info("done → %s", out)


if __name__ == "__main__":
    main()
