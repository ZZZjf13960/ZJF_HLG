"""Expectation ERP: spatiotemporal cluster permutation (compute only).

Pipeline per subject: baseline (-0.5, 0) → resample 250 Hz → crop analysis window
→ average marker 18 (pos) / 19 (neg). Then whole-brain × time cluster tests.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.paths import GROUPS, ensure_stage_dirs  # noqa: E402
from utils.erp import channel_adjacency_from_subject, stack_group  # noqa: E402
from utils.io import list_subjects, load_epochs  # noqa: E402

# --- analysis parameters ---
BASELINE = (-.2, 0.0)
SFREQ = 200
TMIN, TMAX = -.2, 2.5  # post-stimulus window for cluster test
N_PERM = 5000
SEED = 42
ALPHA = 0.05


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
    logger = logging.getLogger("expectation.erp.compute")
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


def _t_threshold(n: int, alpha: float = ALPHA) -> float:
    return float(stats.t.ppf(1 - alpha / 2, n - 1))


def _run_1samp(X: np.ndarray, adjacency, n_perm: int, seed: int):
    """X: (n_subj, n_times, n_chan) difference; two-tailed via abs threshold."""
    from mne.stats import spatio_temporal_cluster_1samp_test

    n = X.shape[0]
    thr = _t_threshold(n)
    t_obs, clusters, pvals, H0 = spatio_temporal_cluster_1samp_test(
        X,
        adjacency=adjacency,
        n_permutations=n_perm,
        threshold=thr,
        tail=0,
        out_type="mask",
        seed=seed,
        n_jobs=10,
        verbose=True,
    )
    return t_obs, clusters, pvals, H0, thr


def _run_indep(X1: np.ndarray, X2: np.ndarray, adjacency, n_perm: int, seed: int):
    """Independent samples cluster test; X*: (n_subj, n_times, n_chan)."""
    from mne.stats import spatio_temporal_cluster_test

    n = min(X1.shape[0], X2.shape[0])
    thr = _t_threshold(n)
    t_obs, clusters, pvals, H0 = spatio_temporal_cluster_test(
        [X1, X2],
        adjacency=adjacency,
        n_permutations=n_perm,
        threshold=thr,
        tail=0,
        out_type="mask",
        seed=seed,
        n_jobs=10,
        verbose=True,
    )
    return t_obs, clusters, pvals, H0, thr


def _pack_clusters(clusters, pvals):
    masks, ps = [], []
    for c, p in zip(clusters, pvals):
        masks.append(np.asarray(c, dtype=bool))
        ps.append(float(p))
    return masks, np.asarray(ps, dtype=float)


def _save_cluster(path: Path, t_obs, masks, ps, thr, **extra) -> int:
    """Save cluster npz; return number of clusters with p < ALPHA."""
    np.savez_compressed(
        path,
        t_obs=t_obs,
        pvals=ps,
        threshold=thr,
        n_clusters=len(masks),
        **{f"mask_{i}": m for i, m in enumerate(masks)},
        **extra,
    )
    return int(np.sum(ps < ALPHA)) if len(ps) else 0


def main() -> None:
    args = _parse_args()
    n_perm = 50 if args.quick else N_PERM
    max_subj = 2 if args.quick else None

    dirs = ensure_stage_dirs("expectation", "erp")
    log = _setup_log(dirs["logs"])
    out = dirs["results"]
    log.info(
        "params baseline=%s sfreq=%s window=(%s,%s) n_perm=%s quick=%s",
        BASELINE,
        SFREQ,
        TMIN,
        TMAX,
        n_perm,
        args.quick,
    )

    prep = dict(baseline=BASELINE, sfreq=SFREQ, tmin=TMIN, tmax=TMAX)
    data = {}
    for g in GROUPS:
        paths = list_subjects("expectation", g)
        if max_subj is not None:
            paths = paths[:max_subj]
        log.info("%s: %d files", g, len(paths))
        pos, neg, times, ch_names, ids = stack_group(paths, load_epochs, **prep)
        data[g] = dict(pos=pos, neg=neg, ids=ids)
        log.info("%s kept %d subjects", g, len(ids))

    # Adjacency from one subject info (EEG → ch_type='eeg'; 'grad' is MEG-only)
    template = list_subjects("expectation", "MDD")[0]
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
        mdd_ids=np.array(data["MDD"]["ids"], dtype=object),
        hc_ids=np.array(data["HC"]["ids"], dtype=object),
    )

    # subject ERPs for plotting / reuse
    np.savez_compressed(
        out / "subject_erps.npz",
        mdd_pos=data["MDD"]["pos"],
        mdd_neg=data["MDD"]["neg"],
        hc_pos=data["HC"]["pos"],
        hc_neg=data["HC"]["neg"],
        times=times,
        ch_names=np.array(ch_names, dtype=object),
    )

    # within-group condition: pos - neg
    for g in GROUPS:
        diff = data[g]["pos"] - data[g]["neg"]
        log.info("cluster 1samp %s pos-neg n=%d", g, diff.shape[0])
        t_obs, clusters, pvals, H0, thr = _run_1samp(diff, adjacency, n_perm, SEED)
        masks, ps = _pack_clusters(clusters, pvals)
        sig = _save_cluster(
            out / f"cluster_{g}_pos_vs_neg.npz",
            t_obs,
            masks,
            ps,
            thr,
            n_subjects=diff.shape[0],
        )
        log.info("%s pos_vs_neg: %d clusters, %d p<%.2f", g, len(ps), sig, ALPHA)

    # valence (expectation) main effect: pos-neg pooled across groups
    v_diff = np.concatenate(
        [
            data["MDD"]["pos"] - data["MDD"]["neg"],
            data["HC"]["pos"] - data["HC"]["neg"],
        ],
        axis=0,
    )
    log.info("cluster 1samp valence main effect pos-neg n=%d", v_diff.shape[0])
    t_obs, clusters, pvals, H0, thr = _run_1samp(v_diff, adjacency, n_perm, SEED)
    masks, ps = _pack_clusters(clusters, pvals)
    sig = _save_cluster(
        out / "cluster_valence_main.npz",
        t_obs,
        masks,
        ps,
        thr,
        n_subjects=v_diff.shape[0],
        n_mdd=data["MDD"]["pos"].shape[0],
        n_hc=data["HC"]["pos"].shape[0],
    )
    log.info("valence_main: %d clusters, %d p<%.2f", len(ps), sig, ALPHA)

    # group main effect: collapse conditions → (pos+neg)/2, MDD vs HC
    g_mdd = 0.5 * (data["MDD"]["pos"] + data["MDD"]["neg"])
    g_hc = 0.5 * (data["HC"]["pos"] + data["HC"]["neg"])
    log.info("cluster indep group main effect MDD vs HC")
    t_obs, clusters, pvals, H0, thr = _run_indep(g_mdd, g_hc, adjacency, n_perm, SEED)
    masks, ps = _pack_clusters(clusters, pvals)
    sig = _save_cluster(
        out / "cluster_group_main.npz",
        t_obs,
        masks,
        ps,
        thr,
        n_mdd=g_mdd.shape[0],
        n_hc=g_hc.shape[0],
    )
    log.info("group_main: %d clusters, %d p<%.2f", len(ps), sig, ALPHA)

    # interaction: group difference of (pos-neg)
    d_mdd = data["MDD"]["pos"] - data["MDD"]["neg"]
    d_hc = data["HC"]["pos"] - data["HC"]["neg"]
    log.info("cluster indep interaction (pos-neg) MDD vs HC")
    t_obs, clusters, pvals, H0, thr = _run_indep(d_mdd, d_hc, adjacency, n_perm, SEED)
    masks, ps = _pack_clusters(clusters, pvals)
    sig = _save_cluster(
        out / "cluster_interaction_pos_minus_neg.npz",
        t_obs,
        masks,
        ps,
        thr,
        n_mdd=d_mdd.shape[0],
        n_hc=d_hc.shape[0],
    )
    log.info("interaction: %d clusters, %d p<%.2f", len(ps), sig, ALPHA)
    log.info("done → %s", out)


if __name__ == "__main__":
    main()
