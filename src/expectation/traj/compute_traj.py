"""Expectation state-space trajectories: centroids, distance, speed (compute only).

Per subject: trial-mean pos/neg centroids → channel z-score → d(t), s(t).
Group PCA on z-scored patterns; cluster tests on d(t) vs baseline and MDD vs HC.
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
from utils.mvpa import pack_clusters, run_1samp_time, run_indep_time, save_cluster  # noqa: E402
from utils.traj import (  # noqa: E402
    fit_group_pca,
    project_trajectory,
    subject_trajectory_metrics,
    subtract_baseline,
)

BASELINE = (-0.2, 0.0)
SFREQ = 200.0
TMIN, TMAX = -0.2, 2.5
N_PERM = 5000
SEED = 42
ALPHA = 0.05
N_PCA = 2


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="2 subj/group, 50 perms")
    p.add_argument("--min-trials", type=int, default=10)
    p.add_argument("--n-perm", type=int, default=N_PERM)
    return p.parse_args()


def _setup_log(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("expectation.traj.compute")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_dir / "compute_traj.log", encoding="utf-8")
    sh = logging.StreamHandler()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _traj_group(paths, prep, log, group: str):
    d_list, s_pos_list, s_neg_list = [], [], []
    z_pos_list, z_neg_list = [], []
    ids, skipped = [], []
    times, ch_names = None, None
    for path in paths:
        epochs = load_epochs(path)
        data = subject_single_trial_data(epochs, **prep)
        if data is None:
            skipped.append(path.stem)
            log.info("%s skip %s (missing/sparse trials)", group, path.stem)
            continue
        m = subject_trajectory_metrics(data["pos"], data["neg"], sfreq=SFREQ)
        d_list.append(m["d"])
        s_pos_list.append(m["s_pos"])
        s_neg_list.append(m["s_neg"])
        z_pos_list.append(m["z_pos"])
        z_neg_list.append(m["z_neg"])
        ids.append(path.stem)
        times = data["times"]
        ch_names = data["ch_names"]
        log.info(
            "%s %s n_pos=%s n_neg=%s mean_d=%.3f",
            group,
            path.stem,
            int(data["n_pos"]),
            int(data["n_neg"]),
            float(m["d"].mean()),
        )
    if not d_list:
        raise RuntimeError(f"No usable subjects in {group}")
    return (
        np.stack(d_list),
        np.stack(s_pos_list),
        np.stack(s_neg_list),
        z_pos_list,
        z_neg_list,
        ids,
        skipped,
        times,
        ch_names,
    )


def main() -> None:
    args = _parse_args()
    n_perm = 50 if args.quick else args.n_perm
    max_subj = 2 if args.quick else None

    dirs = ensure_stage_dirs("expectation", "traj")
    log = _setup_log(dirs["logs"])
    out = dirs["results"]
    prep = dict(
        baseline=BASELINE,
        sfreq=SFREQ,
        tmin=TMIN,
        tmax=TMAX,
        min_trials=args.min_trials,
    )
    log.info("params prep=%s n_perm=%s quick=%s", prep, n_perm, args.quick)

    data = {}
    skipped_all = {}
    all_z_pos, all_z_neg = [], []
    times, ch_names = None, None

    for g in GROUPS:
        paths = list_subjects("expectation", g)
        if max_subj is not None:
            paths = paths[:max_subj]
        log.info("%s: %d files", g, len(paths))
        d, s_pos, s_neg, z_pos, z_neg, ids, skipped, times, ch_names = _traj_group(
            paths, prep, log, g
        )
        data[g] = dict(d=d, s_pos=s_pos, s_neg=s_neg, z_pos=z_pos, z_neg=z_neg, ids=ids)
        skipped_all[g] = skipped
        all_z_pos.extend(z_pos)
        all_z_neg.extend(z_neg)
        log.info("%s kept %d skipped %d", g, len(ids), len(skipped))

    components, evr = fit_group_pca(all_z_pos, all_z_neg, n_components=N_PCA, seed=SEED)
    log.info("PCA explained variance: %s", np.round(evr, 4))

    pc = {g: {} for g in GROUPS}
    for g in GROUPS:
        pos_traj, neg_traj = [], []
        for zp, zn in zip(data[g]["z_pos"], data[g]["z_neg"]):
            pos_traj.append(project_trajectory(zp, components))
            neg_traj.append(project_trajectory(zn, components))
        pc[g]["pos"] = np.stack(pos_traj)
        pc[g]["neg"] = np.stack(neg_traj)

    grp_pos_mean = np.stack([pc[g]["pos"].mean(0) for g in GROUPS])
    grp_neg_mean = np.stack([pc[g]["neg"].mean(0) for g in GROUPS])

    np.savez_compressed(
        out / "subject_traj.npz",
        mdd_d=data["MDD"]["d"],
        mdd_s_pos=data["MDD"]["s_pos"],
        mdd_s_neg=data["MDD"]["s_neg"],
        mdd_pc_pos=pc["MDD"]["pos"],
        mdd_pc_neg=pc["MDD"]["neg"],
        hc_d=data["HC"]["d"],
        hc_s_pos=data["HC"]["s_pos"],
        hc_s_neg=data["HC"]["s_neg"],
        hc_pc_pos=pc["HC"]["pos"],
        hc_pc_neg=pc["HC"]["neg"],
        times=times,
        ch_names=np.array(ch_names, dtype=object),
        mdd_ids=np.array(data["MDD"]["ids"], dtype=object),
        hc_ids=np.array(data["HC"]["ids"], dtype=object),
    )
    np.savez_compressed(
        out / "pca.npz",
        components=components,
        explained_variance_ratio=evr,
        mdd_pc_pos_mean=pc["MDD"]["pos"].mean(0),
        mdd_pc_neg_mean=pc["MDD"]["neg"].mean(0),
        hc_pc_pos_mean=pc["HC"]["pos"].mean(0),
        hc_pc_neg_mean=pc["HC"]["neg"].mean(0),
        grp_pc_pos_mean=grp_pos_mean,
        grp_pc_neg_mean=grp_neg_mean,
        group_labels=np.array(GROUPS, dtype=object),
        times=times,
    )
    np.savez_compressed(
        out / "meta.npz",
        times=times,
        ch_names=np.array(ch_names, dtype=object),
        baseline=np.array(BASELINE),
        sfreq=SFREQ,
        tmin=TMIN,
        tmax=TMAX,
        min_trials=args.min_trials,
        n_perm=n_perm,
        seed=SEED,
        alpha=ALPHA,
        n_pca=N_PCA,
        mdd_ids=np.array(data["MDD"]["ids"], dtype=object),
        hc_ids=np.array(data["HC"]["ids"], dtype=object),
        mdd_skipped=np.array(skipped_all["MDD"], dtype=object),
        hc_skipped=np.array(skipped_all["HC"], dtype=object),
    )

    base_tmin, base_tmax = BASELINE
    for g in GROUPS:
        d_base = np.stack(
            [subtract_baseline(d_i, times, base_tmin, base_tmax) for d_i in data[g]["d"]]
        )
        log.info("cluster 1samp %s d vs baseline n=%d", g, d_base.shape[0])
        t_obs, clusters, pvals, H0, thr = run_1samp_time(
            d_base, chance=0.0, tail=1, n_perm=n_perm, seed=SEED, alpha=ALPHA
        )
        masks, ps = pack_clusters(clusters, pvals)
        sig = save_cluster(
            out / f"cluster_{g}_d_vs_base.npz",
            t_obs,
            masks,
            ps,
            thr,
            n_subjects=d_base.shape[0],
            chance=0.0,
            tail=1,
        )
        log.info("%s d vs base: thr=%.3f, %d clusters, %d p<%.2f", g, thr, len(ps), sig, ALPHA)

    log.info("cluster indep group d MDD vs HC")
    t_obs, clusters, pvals, H0, thr = run_indep_time(
        data["MDD"]["d"],
        data["HC"]["d"],
        n_perm=n_perm,
        seed=SEED,
        alpha=ALPHA,
    )
    masks, ps = pack_clusters(clusters, pvals)
    sig = save_cluster(
        out / "cluster_group_d.npz",
        t_obs,
        masks,
        ps,
        thr,
        n_mdd=data["MDD"]["d"].shape[0],
        n_hc=data["HC"]["d"].shape[0],
        tail=0,
    )
    log.info("group_d: thr=%.3f, %d clusters, %d p<%.2f", thr, len(ps), sig, ALPHA)

    log.info("done -> %s", out)


if __name__ == "__main__":
    main()
