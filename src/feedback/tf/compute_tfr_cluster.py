"""Feedback TFR: spatiotemporal–spectral cluster permutation (compute only).

Reads subject_avg/{MDD,HC}_{c188..c199}.npz, folds into congruency and
feedback-valence factors (mirrors feedback ERP cluster).

Run:
  python src/feedback/tf/compute_tfr_cluster.py
  python src/feedback/tf/compute_tfr_cluster.py --quick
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
from utils.erp import channel_adjacency_from_subject  # noqa: E402
from utils.io import list_subjects  # noqa: E402
from utils.tf import (  # noqa: E402
    FB_COND_MARKERS,
    fold_feedback_tf_power,
    load_subject_avg,
    mask_flat_to_tf,
    tf_space_adjacency,
    tf_to_cluster_X,
)

N_PERM = 5000
SEED = 42
ALPHA = 0.05
N_JOBS = 20


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="2 subjects/group, 50 perms")
    p.add_argument("--n-jobs", type=int, default=N_JOBS)
    p.add_argument("--n-perm", type=int, default=None)
    return p.parse_args()


def _setup_log(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("feedback.tf.cluster")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (
        logging.FileHandler(log_dir / "compute_tfr_cluster.log", encoding="utf-8"),
        logging.StreamHandler(),
    ):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def _t_threshold(df: int, alpha: float = ALPHA) -> float:
    from scipy import stats

    return float(stats.t.ppf(1 - alpha / 2, df))


def _run_1samp(X, adjacency, n_perm, seed, n_jobs):
    from mne.stats import spatio_temporal_cluster_1samp_test, ttest_1samp_no_p

    thr = _t_threshold(X.shape[0] - 1)
    t_obs, clusters, pvals, H0 = spatio_temporal_cluster_1samp_test(
        X, adjacency=adjacency, n_permutations=n_perm, threshold=thr, tail=0,
        stat_fun=ttest_1samp_no_p, out_type="mask", seed=seed, n_jobs=n_jobs, verbose=True,
    )
    return t_obs, clusters, pvals, H0, thr


def _run_indep(X1, X2, adjacency, n_perm, seed, n_jobs):
    from mne.stats import spatio_temporal_cluster_test, ttest_ind_no_p

    thr = _t_threshold(X1.shape[0] + X2.shape[0] - 2)
    t_obs, clusters, pvals, H0 = spatio_temporal_cluster_test(
        [X1, X2], adjacency=adjacency, n_permutations=n_perm, threshold=thr, tail=0,
        stat_fun=ttest_ind_no_p, out_type="mask", seed=seed, n_jobs=n_jobs, verbose=True,
    )
    return t_obs, clusters, pvals, H0, thr


def _pack(clusters, pvals, n_times, n_freq, n_chan):
    masks, ps = [], []
    for c, p in zip(clusters, pvals):
        masks.append(mask_flat_to_tf(c, n_times, n_freq, n_chan))
        ps.append(float(p))
    return masks, np.asarray(ps, dtype=float)


def _save(path: Path, t_obs, masks, ps, shape_tf, thr: float, **extra) -> int:
    n_t, n_f, n_ch = shape_tf
    np.savez_compressed(
        path,
        t_obs=np.asarray(t_obs, dtype=np.float32),
        t_obs_tf=np.asarray(t_obs, dtype=np.float32).reshape(n_t, n_f, n_ch),
        pvals=ps, threshold=float(thr), n_clusters=len(masks),
        shape_tf=np.array(shape_tf, dtype=int),
        **{f"mask_{i}": m for i, m in enumerate(masks)},
        **extra,
    )
    return int(np.sum(ps < ALPHA)) if len(ps) else 0


def _run_save(name, runner, out, log, shape_tf, **extra):
    t_obs, clusters, pvals, H0, thr = runner()
    n_t, n_f, n_ch = shape_tf
    masks, ps = _pack(clusters, pvals, n_t, n_f, n_ch)
    sig = _save(out / f"cluster_{name}.npz", t_obs, masks, ps, shape_tf, thr, **extra)
    log.info("%s: thr=%.3f, %d clusters, %d p<%.2f", name, thr, len(ps), sig, ALPHA)


def _load_group(avg_dir: Path, group: str, max_subj: int | None, log: logging.Logger | None = None):
    loaded = {c: load_subject_avg(avg_dir, group, c) for c in FB_COND_MARKERS}
    ref = loaded["c188"]
    for c, z in loaded.items():
        if z["ids"] != ref["ids"]:
            raise RuntimeError(f"{group}: {c} subject id mismatch vs c188")
    n_all = len(ref["ids"])
    keep = np.ones(n_all, dtype=bool)
    for c in FB_COND_MARKERS:
        keep &= ~np.isnan(loaded[c]["power"]).reshape(n_all, -1).any(axis=1)
    if not keep.all() and log is not None:
        dropped = [ref["ids"][i] for i in np.flatnonzero(~keep)]
        log.warning("%s: drop NaN subjects %s", group, dropped)
    ids = [ref["ids"][i] for i in np.flatnonzero(keep)]
    raw = {c: loaded[c]["power"][keep] for c in FB_COND_MARKERS}
    if max_subj is not None:
        raw = {c: raw[c][:max_subj] for c in FB_COND_MARKERS}
        ids = ids[:max_subj]
    folded = fold_feedback_tf_power(raw)
    return {
        **folded,
        "ids": ids,
        "times": ref["times"],
        "freqs": ref["freqs"],
        "ch_names": ref["ch_names"],
    }


def _run_factor(log, out, data, a_key, b_key, within, main, group, inter, kw, shape_tf):
    for g in GROUPS:
        X = tf_to_cluster_X(data[g][a_key] - data[g][b_key])
        log.info("1samp %s %s n=%d", g, within, X.shape[0])
        _run_save(
            f"{g}_{within}", lambda X=X: _run_1samp(X, **kw),
            out, log, shape_tf, n_subjects=X.shape[0],
        )
    v = tf_to_cluster_X(
        np.concatenate(
            [data["MDD"][a_key] - data["MDD"][b_key], data["HC"][a_key] - data["HC"][b_key]], 0
        )
    )
    log.info("1samp %s n=%d", main, v.shape[0])
    _run_save(main, lambda: _run_1samp(v, **kw), out, log, shape_tf, n_subjects=v.shape[0])

    g_mdd = tf_to_cluster_X(0.5 * (data["MDD"][a_key] + data["MDD"][b_key]))
    g_hc = tf_to_cluster_X(0.5 * (data["HC"][a_key] + data["HC"][b_key]))
    log.info("indep %s", group)
    _run_save(
        group, lambda: _run_indep(g_mdd, g_hc, **kw), out, log, shape_tf,
        n_mdd=g_mdd.shape[0], n_hc=g_hc.shape[0],
    )
    d_mdd = tf_to_cluster_X(data["MDD"][a_key] - data["MDD"][b_key])
    d_hc = tf_to_cluster_X(data["HC"][a_key] - data["HC"][b_key])
    log.info("indep %s", inter)
    _run_save(
        inter, lambda: _run_indep(d_mdd, d_hc, **kw), out, log, shape_tf,
        n_mdd=d_mdd.shape[0], n_hc=d_hc.shape[0],
    )


def main() -> None:
    args = _parse_args()
    n_perm = 50 if args.quick else (args.n_perm or N_PERM)
    max_subj = 2 if args.quick else None

    dirs = ensure_stage_dirs("feedback", "tf")
    log = _setup_log(dirs["logs"])
    avg_dir = dirs["results"] / "subject_avg"
    out = dirs["results"] / "cluster"
    out.mkdir(parents=True, exist_ok=True)

    data = {g: _load_group(avg_dir, g, max_subj, log) for g in GROUPS}
    times, freqs, ch_names = data["MDD"]["times"], data["MDD"]["freqs"], data["MDD"]["ch_names"]
    n_t, n_f, n_ch = len(times), len(freqs), len(ch_names)
    shape_tf = (n_t, n_f, n_ch)
    log.info(
        "TF cluster n_perm=%s shape=(t=%d,f=%d,ch=%d) quick=%s",
        n_perm, n_t, n_f, n_ch, args.quick,
    )

    template = list_subjects("feedback", "MDD")[0]
    ch_adj, adj_names = channel_adjacency_from_subject(template, ch_type="eeg")
    if [c.lower() for c in adj_names] != [c.lower() for c in ch_names]:
        raise RuntimeError("Adjacency channel order mismatch vs subject_avg")
    adjacency = tf_space_adjacency(ch_adj, n_f)
    log.info("adjacency space=%s nnz=%s", adjacency.shape, adjacency.nnz)

    np.savez_compressed(
        out / "meta.npz",
        times=times, freqs=freqs, ch_names=np.array(ch_names, dtype=object),
        n_perm=n_perm, seed=SEED, alpha=ALPHA, stat_fun="t",
        mdd_ids=np.array(data["MDD"]["ids"], dtype=object),
        hc_ids=np.array(data["HC"]["ids"], dtype=object),
    )

    kw = dict(adjacency=adjacency, n_perm=n_perm, seed=SEED, n_jobs=args.n_jobs)
    _run_factor(
        log, out, data, "cong", "conf", "cong_vs_conf",
        "congruency_main", "group_main_cong", "interaction_cong_minus_conf",
        kw, shape_tf,
    )
    _run_factor(
        log, out, data, "fb_pos", "fb_neg", "fbpos_vs_fbneg",
        "fb_valence_main", "group_main_fb", "interaction_fbpos_minus_fbneg",
        kw, shape_tf,
    )
    log.info("done → %s", out)


if __name__ == "__main__":
    main()
