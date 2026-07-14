"""Feedback ERP: spatiotemporal cluster permutation (compute only).

Four conditions (188/189/198/199) → fold into congruency and feedback-valence
factors; each factor gets within-group / main / group / interaction clusters.

  python src/feedback/erp/compute_cluster.py
  python src/feedback/erp/compute_cluster.py --quick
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
from utils.erp import (  # noqa: E402
    FB_COND_KEYS,
    channel_adjacency_from_subject,
    stack_group_feedback,
)
from utils.io import list_subjects, load_epochs  # noqa: E402

BASELINE = (-0.2, 0.0)
SFREQ = 200
TMIN, TMAX = -0.2, 2.5
N_PERM = 5000
SEED = 42
ALPHA = 0.05
# MDD003 last epoch is all-zero (corrupt trailing segment in .set)
DROP_LAST_EPOCH = {"MDD003"}


def _drop_last_epoch_if_needed(epochs, sid: str, log: logging.Logger):
    if sid not in DROP_LAST_EPOCH or len(epochs) == 0:
        return epochs
    log.warning("%s: drop last epoch (all-zero trailing segment) %d → %d", sid, len(epochs), len(epochs) - 1)
    return epochs[:-1]


def _load_epochs(path: Path, log: logging.Logger):
    epochs = load_epochs(path)
    return _drop_last_epoch_if_needed(epochs, path.stem, log)


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--quick",
        action="store_true",
        help="2 subjects/group, 50 permutations (pipeline check only)",
    )
    return p.parse_args()


def _setup_log(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("feedback.erp.compute")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_dir / "compute_cluster.log", encoding="utf-8")
    sh = logging.StreamHandler()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _t_threshold(df: int, alpha: float = ALPHA) -> float:
    from scipy import stats

    return float(stats.t.ppf(1 - alpha / 2, df))


def _run_1samp(X: np.ndarray, adjacency, n_perm: int, seed: int):
    from mne.stats import spatio_temporal_cluster_1samp_test, ttest_1samp_no_p

    thr = _t_threshold(X.shape[0] - 1)
    t_obs, clusters, pvals, H0 = spatio_temporal_cluster_1samp_test(
        X, adjacency=adjacency, n_permutations=n_perm, threshold=thr, tail=0,
        stat_fun=ttest_1samp_no_p, out_type="mask", seed=seed, n_jobs=10, verbose=True,
    )
    return t_obs, clusters, pvals, H0, thr


def _run_indep(X1: np.ndarray, X2: np.ndarray, adjacency, n_perm: int, seed: int):
    from mne.stats import spatio_temporal_cluster_test, ttest_ind_no_p

    thr = _t_threshold(X1.shape[0] + X2.shape[0] - 2)
    t_obs, clusters, pvals, H0 = spatio_temporal_cluster_test(
        [X1, X2], adjacency=adjacency, n_permutations=n_perm, threshold=thr, tail=0,
        stat_fun=ttest_ind_no_p, out_type="mask", seed=seed, n_jobs=10, verbose=True,
    )
    return t_obs, clusters, pvals, H0, thr


def _pack_clusters(clusters, pvals):
    masks, ps = [], []
    for c, p in zip(clusters, pvals):
        masks.append(np.asarray(c, dtype=bool))
        ps.append(float(p))
    return masks, np.asarray(ps, dtype=float)


def _save_cluster(path: Path, t_obs, masks, ps, thr: float, **extra) -> int:
    np.savez_compressed(
        path,
        t_obs=t_obs,
        pvals=ps,
        threshold=float(thr),
        n_clusters=len(masks),
        **{f"mask_{i}": m for i, m in enumerate(masks)},
        **extra,
    )
    return int(np.sum(ps < ALPHA)) if len(ps) else 0


def _fold_factors(conds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Fold four markers into cong/conf and fb_pos/fb_neg."""
    return {
        "cong": 0.5 * (conds["c188"] + conds["c199"]),
        "conf": 0.5 * (conds["c189"] + conds["c198"]),
        "fb_pos": 0.5 * (conds["c188"] + conds["c198"]),
        "fb_neg": 0.5 * (conds["c189"] + conds["c199"]),
    }


def _save_1samp(log, out, name, X, adjacency, n_perm, **extra):
    log.info("cluster 1samp %s n=%d", name, X.shape[0])
    t_obs, clusters, pvals, H0, thr = _run_1samp(X, adjacency, n_perm, SEED)
    masks, ps = _pack_clusters(clusters, pvals)
    sig = _save_cluster(out / f"cluster_{name}.npz", t_obs, masks, ps, thr, **extra)
    log.info("%s: thr=%.3f, %d clusters, %d p<%.2f", name, thr, len(ps), sig, ALPHA)


def _save_indep(log, out, name, X1, X2, adjacency, n_perm, **extra):
    log.info("cluster indep %s", name)
    t_obs, clusters, pvals, H0, thr = _run_indep(X1, X2, adjacency, n_perm, SEED)
    masks, ps = _pack_clusters(clusters, pvals)
    sig = _save_cluster(out / f"cluster_{name}.npz", t_obs, masks, ps, thr, **extra)
    log.info("%s: thr=%.3f, %d clusters, %d p<%.2f", name, thr, len(ps), sig, ALPHA)


def _run_factor(log, out, data, a_key, b_key, within, main, group, inter, adj, n_perm):
    """Within-group A−B, pooled main, group main on avg(A,B), interaction A−B."""
    for g in GROUPS:
        diff = data[g][a_key] - data[g][b_key]
        _save_1samp(log, out, f"{g}_{within}", diff, adj, n_perm, n_subjects=diff.shape[0])
    v_diff = np.concatenate(
        [data["MDD"][a_key] - data["MDD"][b_key], data["HC"][a_key] - data["HC"][b_key]]
    )
    _save_1samp(
        log, out, main, v_diff, adj, n_perm,
        n_subjects=v_diff.shape[0],
        n_mdd=data["MDD"][a_key].shape[0], n_hc=data["HC"][a_key].shape[0],
    )
    g_mdd = 0.5 * (data["MDD"][a_key] + data["MDD"][b_key])
    g_hc = 0.5 * (data["HC"][a_key] + data["HC"][b_key])
    _save_indep(
        log, out, group, g_mdd, g_hc, adj, n_perm,
        n_mdd=g_mdd.shape[0], n_hc=g_hc.shape[0],
    )
    d_mdd = data["MDD"][a_key] - data["MDD"][b_key]
    d_hc = data["HC"][a_key] - data["HC"][b_key]
    _save_indep(
        log, out, inter, d_mdd, d_hc, adj, n_perm,
        n_mdd=d_mdd.shape[0], n_hc=d_hc.shape[0],
    )


def main() -> None:
    args = _parse_args()
    n_perm = 50 if args.quick else N_PERM
    max_subj = 2 if args.quick else None

    dirs = ensure_stage_dirs("feedback", "erp")
    log = _setup_log(dirs["logs"])
    out = dirs["results"]
    log.info(
        "params baseline=%s sfreq=%s window=(%s,%s) n_perm=%s quick=%s",
        BASELINE, SFREQ, TMIN, TMAX, n_perm, args.quick,
    )

    prep = dict(baseline=BASELINE, sfreq=SFREQ, tmin=TMIN, tmax=TMAX)
    raw: dict = {}
    data: dict = {}
    times, ch_names = None, None
    for g in GROUPS:
        paths = list_subjects("feedback", g)
        if max_subj is not None:
            paths = paths[:max_subj]
        log.info("%s: %d files", g, len(paths))
        conds, times, ch_names, ids = stack_group_feedback(
            paths, lambda p: _load_epochs(p, log), log=log, **prep
        )
        raw[g] = {**conds, "ids": ids}
        data[g] = {**_fold_factors(conds), "ids": ids}
        log.info("%s kept %d / %d subjects (all 4 conditions)", g, len(ids), len(paths))

    template = list_subjects("feedback", "MDD")[0]
    adjacency, adj_names = channel_adjacency_from_subject(template, ch_type="eeg")
    if list(adj_names) != list(ch_names) and [c.lower() for c in adj_names] != [
        c.lower() for c in ch_names
    ]:
        raise RuntimeError(
            f"Adjacency channel order mismatch:\n{adj_names}\nvs\n{ch_names}"
        )
    log.info("adjacency from %s shape=%s nnz=%s", template.name, adjacency.shape, adjacency.nnz)

    np.savez_compressed(
        out / "meta.npz",
        times=times,
        ch_names=np.array(ch_names, dtype=object),
        baseline=np.array(BASELINE),
        sfreq=SFREQ,
        tmin=TMIN,
        tmax=TMAX,
        n_perm=n_perm,
        seed=SEED,
        mdd_ids=np.array(raw["MDD"]["ids"], dtype=object),
        hc_ids=np.array(raw["HC"]["ids"], dtype=object),
    )
    erp_kw = {"times": times, "ch_names": np.array(ch_names, dtype=object)}
    for g, prefix in (("MDD", "mdd"), ("HC", "hc")):
        for k in FB_COND_KEYS:
            erp_kw[f"{prefix}_{k}"] = raw[g][k]
    np.savez_compressed(out / "subject_erps.npz", **erp_kw)

    _run_factor(
        log, out, data, "cong", "conf", "cong_vs_conf",
        "congruency_main", "group_main_cong", "interaction_cong_minus_conf",
        adjacency, n_perm,
    )
    _run_factor(
        log, out, data, "fb_pos", "fb_neg", "fbpos_vs_fbneg",
        "fb_valence_main", "group_main_fb", "interaction_fbpos_minus_fbneg",
        adjacency, n_perm,
    )
    log.info("done → %s", out)


if __name__ == "__main__":
    main()
