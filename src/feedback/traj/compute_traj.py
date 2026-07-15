"""Feedback state-space trajectories: cong vs conf centroids, distance, speed.

Per subject: pool 188+199 -> cong, 189+198 -> conf -> trial-mean centroids,
channel z-score -> d(t), s(t). Group PCA; cluster tests on d(t).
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
from utils.erp import subject_feedback_congruency_trials  # noqa: E402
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
DROP_LAST_EPOCH = {"MDD003"}


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="2 subj/group, 50 perms")
    p.add_argument("--min-trials", type=int, default=10)
    p.add_argument("--n-perm", type=int, default=N_PERM)
    return p.parse_args()


def _setup_log(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("feedback.traj.compute")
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


def _drop_last_epoch_if_needed(epochs, sid: str, log: logging.Logger):
    if sid not in DROP_LAST_EPOCH or len(epochs) == 0:
        return epochs
    log.warning("%s: drop last epoch %d -> %d", sid, len(epochs), len(epochs) - 1)
    return epochs[:-1]


def _traj_group(paths, prep, log, group: str):
    d_list, s_cong_list, s_conf_list = [], [], []
    z_cong_list, z_conf_list = [], []
    ids, skipped = [], []
    times, ch_names = None, None
    for path in paths:
        sid = path.stem
        try:
            epochs = load_epochs(path)
        except Exception as e:
            skipped.append(sid)
            log.warning("%s skip load %s: %s", group, sid, e)
            continue
        epochs = _drop_last_epoch_if_needed(epochs, sid, log)
        data = subject_feedback_congruency_trials(epochs, **prep)
        if data is None:
            skipped.append(sid)
            log.info("%s skip %s (missing/sparse cong or conf)", group, sid)
            continue
        m = subject_trajectory_metrics(data["cong"], data["conf"], sfreq=SFREQ)
        d_list.append(m["d"])
        s_cong_list.append(m["s_pos"])
        s_conf_list.append(m["s_neg"])
        z_cong_list.append(m["z_pos"])
        z_conf_list.append(m["z_neg"])
        ids.append(sid)
        times = data["times"]
        ch_names = data["ch_names"]
        log.info(
            "%s %s n_cong=%s n_conf=%s mean_d=%.3f",
            group,
            sid,
            int(data["n_cong"]),
            int(data["n_conf"]),
            float(m["d"].mean()),
        )
    if not d_list:
        raise RuntimeError(f"No usable subjects in {group}")
    return (
        np.stack(d_list),
        np.stack(s_cong_list),
        np.stack(s_conf_list),
        z_cong_list,
        z_conf_list,
        ids,
        skipped,
        times,
        ch_names,
    )


def main() -> None:
    args = _parse_args()
    n_perm = 50 if args.quick else args.n_perm
    max_subj = 2 if args.quick else None

    dirs = ensure_stage_dirs("feedback", "traj")
    log = _setup_log(dirs["logs"])
    out = dirs["results"]
    prep = dict(
        baseline=BASELINE,
        sfreq=SFREQ,
        tmin=TMIN,
        tmax=TMAX,
        min_trials=args.min_trials,
    )
    log.info("params contrast=cong_vs_conf prep=%s n_perm=%s quick=%s", prep, n_perm, args.quick)

    data = {}
    skipped_all = {}
    all_z_cong, all_z_conf = [], []
    times, ch_names = None, None

    for g in GROUPS:
        paths = list_subjects("feedback", g)
        if max_subj is not None:
            paths = paths[:max_subj]
        log.info("%s: %d files", g, len(paths))
        d, s_cong, s_conf, z_cong, z_conf, ids, skipped, times, ch_names = _traj_group(
            paths, prep, log, g
        )
        data[g] = dict(
            d=d, s_cong=s_cong, s_conf=s_conf, z_cong=z_cong, z_conf=z_conf, ids=ids
        )
        skipped_all[g] = skipped
        all_z_cong.extend(z_cong)
        all_z_conf.extend(z_conf)
        log.info("%s kept %d skipped %d", g, len(ids), len(skipped))

    components, evr = fit_group_pca(all_z_cong, all_z_conf, n_components=N_PCA, seed=SEED)
    log.info("PCA explained variance: %s", np.round(evr, 4))

    pc = {g: {} for g in GROUPS}
    for g in GROUPS:
        cong_traj, conf_traj = [], []
        for zc, zf in zip(data[g]["z_cong"], data[g]["z_conf"]):
            cong_traj.append(project_trajectory(zc, components))
            conf_traj.append(project_trajectory(zf, components))
        pc[g]["cong"] = np.stack(cong_traj)
        pc[g]["conf"] = np.stack(conf_traj)

    np.savez_compressed(
        out / "subject_traj.npz",
        mdd_d=data["MDD"]["d"],
        mdd_s_cong=data["MDD"]["s_cong"],
        mdd_s_conf=data["MDD"]["s_conf"],
        mdd_pc_cong=pc["MDD"]["cong"],
        mdd_pc_conf=pc["MDD"]["conf"],
        hc_d=data["HC"]["d"],
        hc_s_cong=data["HC"]["s_cong"],
        hc_s_conf=data["HC"]["s_conf"],
        hc_pc_cong=pc["HC"]["cong"],
        hc_pc_conf=pc["HC"]["conf"],
        times=times,
        ch_names=np.array(ch_names, dtype=object),
        mdd_ids=np.array(data["MDD"]["ids"], dtype=object),
        hc_ids=np.array(data["HC"]["ids"], dtype=object),
        contrast="cong_vs_conf",
    )
    np.savez_compressed(
        out / "pca.npz",
        components=components,
        explained_variance_ratio=evr,
        mdd_pc_cong_mean=pc["MDD"]["cong"].mean(0),
        mdd_pc_conf_mean=pc["MDD"]["conf"].mean(0),
        hc_pc_cong_mean=pc["HC"]["cong"].mean(0),
        hc_pc_conf_mean=pc["HC"]["conf"].mean(0),
        grp_pc_cong_mean=np.stack([pc[g]["cong"].mean(0) for g in GROUPS]),
        grp_pc_conf_mean=np.stack([pc[g]["conf"].mean(0) for g in GROUPS]),
        group_labels=np.array(GROUPS, dtype=object),
        times=times,
        contrast="cong_vs_conf",
    )
    np.savez_compressed(
        out / "meta.npz",
        times=times,
        ch_names=np.array(ch_names, dtype=object),
        contrast="cong_vs_conf",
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
