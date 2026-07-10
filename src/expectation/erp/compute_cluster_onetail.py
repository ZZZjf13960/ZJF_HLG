"""Expectation ERP cluster tests with one-tailed permutation (tail=±1).

Does NOT modify compute_cluster.py (two-tailed). Same preprocessing & contrasts;
results go to results/expectation/erp/tail_pos/ and tail_neg/.

  tail=1  → positive effects (pos>neg, MDD>HC, …)
  tail=-1 → negative effects

Run:
  python src/expectation/erp/compute_cluster_onetail.py
  python src/expectation/erp/compute_cluster_onetail.py --tail 1
  python src/expectation/erp/compute_cluster_onetail.py --quick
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

BASELINE = (-0.2, 0.0)
SFREQ = 200.0
TMIN, TMAX = -0.2, 2.5
N_PERM = 5000
SEED = 42
ALPHA = 0.05
TAILS = (1, -1)
TAIL_DIR = {1: "tail_pos", -1: "tail_neg"}


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument(
        "--tail",
        type=int,
        choices=(1, -1),
        default=None,
        help="Run only this tail; default runs both",
    )
    return p.parse_args()


def _setup_log(log_dir: Path, name: str) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (
        logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8"),
        logging.StreamHandler(),
    ):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def _t_threshold(n: int, tail: int, alpha: float = ALPHA) -> float:
    """One-sided critical t; sign matches MNE tail convention."""
    thr = float(stats.t.ppf(1 - alpha/2, n - 1))
    return thr if tail == 1 else -thr


def _run_1samp(X, adjacency, n_perm, seed, tail):
    from mne.stats import spatio_temporal_cluster_1samp_test

    thr = _t_threshold(X.shape[0], tail)
    t_obs, clusters, pvals, H0 = spatio_temporal_cluster_1samp_test(
        X,
        adjacency=adjacency,
        n_permutations=n_perm,
        threshold=thr,
        tail=tail,
        out_type="mask",
        seed=seed,
        n_jobs=20,
        verbose=True,
    )
    return t_obs, clusters, pvals, H0, thr


def _run_indep(X1, X2, adjacency, n_perm, seed, tail):
    from mne.stats import spatio_temporal_cluster_test

    thr = _t_threshold(min(X1.shape[0], X2.shape[0]), tail)
    t_obs, clusters, pvals, H0 = spatio_temporal_cluster_test(
        [X1, X2],
        adjacency=adjacency,
        n_permutations=n_perm,
        threshold=thr,
        tail=tail,
        out_type="mask",
        seed=seed,
        n_jobs=20,
        verbose=True,
    )
    return t_obs, clusters, pvals, H0, thr


def _pack(clusters, pvals):
    masks = [np.asarray(c, dtype=bool) for c in clusters]
    return masks, np.asarray([float(p) for p in pvals], dtype=float)


def _save(path, t_obs, masks, ps, thr, tail, **extra) -> int:
    np.savez_compressed(
        path,
        t_obs=t_obs,
        pvals=ps,
        threshold=thr,
        tail=tail,
        n_clusters=len(masks),
        **{f"mask_{i}": m for i, m in enumerate(masks)},
        **extra,
    )
    return int(np.sum(ps < ALPHA)) if len(ps) else 0


def _run_all_contrasts(data, adjacency, out: Path, log, n_perm: int, tail: int):
    out.mkdir(parents=True, exist_ok=True)

    for g in GROUPS:
        diff = data[g]["pos"] - data[g]["neg"]
        log.info("1samp %s pos-neg tail=%s n=%d", g, tail, diff.shape[0])
        t_obs, clusters, pvals, H0, thr = _run_1samp(diff, adjacency, n_perm, SEED, tail)
        masks, ps = _pack(clusters, pvals)
        sig = _save(
            out / f"cluster_{g}_pos_vs_neg.npz",
            t_obs,
            masks,
            ps,
            thr,
            tail,
            n_subjects=diff.shape[0],
        )
        log.info("%s pos_vs_neg: %d clusters, %d p<%.2f", g, len(ps), sig, ALPHA)

    v_diff = np.concatenate(
        [data["MDD"]["pos"] - data["MDD"]["neg"], data["HC"]["pos"] - data["HC"]["neg"]],
        axis=0,
    )
    log.info("1samp valence main tail=%s n=%d", tail, v_diff.shape[0])
    t_obs, clusters, pvals, H0, thr = _run_1samp(v_diff, adjacency, n_perm, SEED, tail)
    masks, ps = _pack(clusters, pvals)
    sig = _save(
        out / "cluster_valence_main.npz",
        t_obs,
        masks,
        ps,
        thr,
        tail,
        n_subjects=v_diff.shape[0],
    )
    log.info("valence_main: %d clusters, %d p<%.2f", len(ps), sig, ALPHA)

    g_mdd = 0.5 * (data["MDD"]["pos"] + data["MDD"]["neg"])
    g_hc = 0.5 * (data["HC"]["pos"] + data["HC"]["neg"])
    log.info("indep group main MDD vs HC tail=%s", tail)
    t_obs, clusters, pvals, H0, thr = _run_indep(g_mdd, g_hc, adjacency, n_perm, SEED, tail)
    masks, ps = _pack(clusters, pvals)
    sig = _save(
        out / "cluster_group_main.npz",
        t_obs,
        masks,
        ps,
        thr,
        tail,
        n_mdd=g_mdd.shape[0],
        n_hc=g_hc.shape[0],
    )
    log.info("group_main: %d clusters, %d p<%.2f", len(ps), sig, ALPHA)

    d_mdd = data["MDD"]["pos"] - data["MDD"]["neg"]
    d_hc = data["HC"]["pos"] - data["HC"]["neg"]
    log.info("indep interaction tail=%s", tail)
    t_obs, clusters, pvals, H0, thr = _run_indep(d_mdd, d_hc, adjacency, n_perm, SEED, tail)
    masks, ps = _pack(clusters, pvals)
    sig = _save(
        out / "cluster_interaction_pos_minus_neg.npz",
        t_obs,
        masks,
        ps,
        thr,
        tail,
        n_mdd=d_mdd.shape[0],
        n_hc=d_hc.shape[0],
    )
    log.info("interaction: %d clusters, %d p<%.2f", len(ps), sig, ALPHA)


def main() -> None:
    args = _parse_args()
    n_perm = 50 if args.quick else N_PERM
    max_subj = 2 if args.quick else None
    tails = (args.tail,) if args.tail is not None else TAILS

    dirs = ensure_stage_dirs("expectation", "erp")
    log = _setup_log(dirs["logs"], "compute_cluster_onetail")
    root_out = dirs["results"]
    log.info(
        "onetail baseline=%s sfreq=%s window=(%s,%s) n_perm=%s tails=%s",
        BASELINE,
        SFREQ,
        TMIN,
        TMAX,
        n_perm,
        tails,
    )

    prep = dict(baseline=BASELINE, sfreq=SFREQ, tmin=TMIN, tmax=TMAX)
    data = {}
    for g in GROUPS:
        paths = list_subjects("expectation", g)
        if max_subj is not None:
            paths = paths[:max_subj]
        pos, neg, times, ch_names, ids = stack_group(paths, load_epochs, **prep)
        data[g] = dict(pos=pos, neg=neg, ids=ids)
        log.info("%s kept %d", g, len(ids))

    template = list_subjects("expectation", "MDD")[0]
    adjacency, adj_names = channel_adjacency_from_subject(template, ch_type="eeg")
    if [c.lower() for c in adj_names] != [c.lower() for c in ch_names]:
        raise RuntimeError("Adjacency channel order mismatch")

    # shared ERP arrays once
    np.savez_compressed(
        root_out / "subject_erps.npz",
        mdd_pos=data["MDD"]["pos"],
        mdd_neg=data["MDD"]["neg"],
        hc_pos=data["HC"]["pos"],
        hc_neg=data["HC"]["neg"],
        times=times,
        ch_names=np.array(ch_names, dtype=object),
    )

    for tail in tails:
        out = root_out / TAIL_DIR[tail]
        out.mkdir(parents=True, exist_ok=True)
        log.info("=== tail=%s → %s ===", tail, out)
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
            tail=tail,
            mdd_ids=np.array(data["MDD"]["ids"], dtype=object),
            hc_ids=np.array(data["HC"]["ids"], dtype=object),
        )
        _run_all_contrasts(data, adjacency, out, log, n_perm, tail)

    log.info("done")


if __name__ == "__main__":
    main()
