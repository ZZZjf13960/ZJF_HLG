"""Expectation TFR: spatiotemporal–spectral cluster permutation (compute only).

Reads subject_avg/{MDD,HC}_{pos,neg}.npz from compute_tfr.py.
Searches the full time × frequency × channel space (two-tailed).
stat_fun = t-test; threshold = t critical value (df, alpha=0.05, two-tailed).

Data layout for MNE:
  X: (n_subj, n_times, n_freq*n_chan)
  adjacency: combine_adjacency(n_freq, channel_adjacency)

Contrasts mirror ERP cluster:
  within-group pos−neg, valence main, group main, interaction.

Run:
  python src/expectation/tf/compute_tfr_cluster.py
  python src/expectation/tf/compute_tfr_cluster.py --quick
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
    p.add_argument(
        "--quick",
        action="store_true",
        help="2 subjects/group, 50 permutations (pipeline check only)",
    )
    p.add_argument("--n-jobs", type=int, default=N_JOBS)
    p.add_argument("--n-perm", type=int, default=None)
    return p.parse_args()


def _setup_log(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("expectation.tf.cluster")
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
        pvals=ps,
        threshold=float(thr),
        n_clusters=len(masks),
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


def _load_group(avg_dir: Path, group: str, max_subj: int | None):
    pos = load_subject_avg(avg_dir, group, "pos")
    neg = load_subject_avg(avg_dir, group, "neg")
    if pos["ids"] != neg["ids"]:
        raise RuntimeError(f"{group}: pos/neg subject id mismatch")
    n = len(pos["ids"]) if max_subj is None else min(max_subj, len(pos["ids"]))
    return {
        "pos": pos["power"][:n],
        "neg": neg["power"][:n],
        "ids": pos["ids"][:n],
        "times": pos["times"],
        "freqs": pos["freqs"],
        "ch_names": pos["ch_names"],
    }


def main() -> None:
    args = _parse_args()
    n_perm = 50 if args.quick else (args.n_perm or N_PERM)
    max_subj = 2 if args.quick else None

    dirs = ensure_stage_dirs("expectation", "tf")
    log = _setup_log(dirs["logs"])
    avg_dir = dirs["results"] / "subject_avg"
    out = dirs["results"] / "cluster"
    out.mkdir(parents=True, exist_ok=True)

    data = {g: _load_group(avg_dir, g, max_subj) for g in GROUPS}
    times, freqs, ch_names = data["MDD"]["times"], data["MDD"]["freqs"], data["MDD"]["ch_names"]
    n_t, n_f, n_ch = len(times), len(freqs), len(ch_names)
    shape_tf = (n_t, n_f, n_ch)
    log.info(
        "TF cluster n_perm=%s shape=(t=%d,f=%d,ch=%d) features=%d quick=%s",
        n_perm,
        n_t,
        n_f,
        n_ch,
        n_t * n_f * n_ch,
        args.quick,
    )

    template = list_subjects("expectation", "MDD")[0]
    ch_adj, adj_names = channel_adjacency_from_subject(template, ch_type="eeg")
    if [c.lower() for c in adj_names] != [c.lower() for c in ch_names]:
        raise RuntimeError("Adjacency channel order mismatch vs subject_avg")
    adjacency = tf_space_adjacency(ch_adj, n_f)
    log.info("adjacency space=%s nnz=%s", adjacency.shape, adjacency.nnz)

    np.savez_compressed(
        out / "meta.npz",
        times=times,
        freqs=freqs,
        ch_names=np.array(ch_names, dtype=object),
        n_perm=n_perm,
        seed=SEED,
        alpha=ALPHA,
        stat_fun="t",
        mdd_ids=np.array(data["MDD"]["ids"], dtype=object),
        hc_ids=np.array(data["HC"]["ids"], dtype=object),
    )

    kw = dict(adjacency=adjacency, n_perm=n_perm, seed=SEED, n_jobs=args.n_jobs)
    for g in GROUPS:
        X = tf_to_cluster_X(data[g]["pos"] - data[g]["neg"])
        log.info("1samp %s pos-neg n=%d X=%s", g, X.shape[0], X.shape)
        _run_save(f"{g}_pos_vs_neg", lambda X=X: _run_1samp(X, **kw), out, log, shape_tf, n_subjects=X.shape[0])

    v = tf_to_cluster_X(
        np.concatenate([data["MDD"]["pos"] - data["MDD"]["neg"], data["HC"]["pos"] - data["HC"]["neg"]], 0)
    )
    log.info("1samp valence main n=%d", v.shape[0])
    _run_save("valence_main", lambda: _run_1samp(v, **kw), out, log, shape_tf, n_subjects=v.shape[0])

    g_mdd = tf_to_cluster_X(0.5 * (data["MDD"]["pos"] + data["MDD"]["neg"]))
    g_hc = tf_to_cluster_X(0.5 * (data["HC"]["pos"] + data["HC"]["neg"]))
    log.info("indep group main MDD vs HC")
    _run_save(
        "group_main",
        lambda: _run_indep(g_mdd, g_hc, **kw),
        out,
        log,
        shape_tf,
        n_mdd=g_mdd.shape[0],
        n_hc=g_hc.shape[0],
    )

    d_mdd = tf_to_cluster_X(data["MDD"]["pos"] - data["MDD"]["neg"])
    d_hc = tf_to_cluster_X(data["HC"]["pos"] - data["HC"]["neg"])
    log.info("indep interaction (pos-neg) MDD vs HC")
    _run_save(
        "interaction_pos_minus_neg",
        lambda: _run_indep(d_mdd, d_hc, **kw),
        out,
        log,
        shape_tf,
        n_mdd=d_mdd.shape[0],
        n_hc=d_hc.shape[0],
    )
    log.info("done → %s", out)


if __name__ == "__main__":
    main()
