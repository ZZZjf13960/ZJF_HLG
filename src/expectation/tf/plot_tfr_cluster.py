"""Plot expectation TF cluster t-maps (Nature-style).

For each contrast / significant cluster:
  - t-map: mean t over channels that belong to the cluster
  - highlight: TF points where ANY channel is in the cluster (opaque);
    elsewhere faded; black contour around the highlight

Prefer conda base. Run:
  python src/expectation/tf/plot_tfr_cluster.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from numpy.ma import masked_where

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.paths import ensure_stage_dirs  # noqa: E402

ALPHA = 0.07
FADE = 0.22
CONTRASTS = (
    ("cluster_MDD_pos_vs_neg.npz", "MDD pos−neg"),
    ("cluster_HC_pos_vs_neg.npz", "HC pos−neg"),
    ("cluster_valence_main.npz", "Valence main"),
    ("cluster_group_main.npz", "Group main"),
    ("cluster_interaction_pos_minus_neg.npz", "Interaction"),
)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)


def save_pub(fig, stem: Path, dpi: int = 300) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.png", dpi=dpi, bbox_inches="tight")


def sig_clusters(z, alpha: float = ALPHA):
    """Return list of (size, idx, mask, p) sorted by size descending."""
    n = int(z["n_clusters"])
    pvals = np.asarray(z["pvals"], dtype=float)
    out = []
    for i in range(n):
        p = float(pvals[i])
        if p >= alpha:
            continue
        mask = np.asarray(z[f"mask_{i}"], dtype=bool)  # (n_t, n_f, n_ch)
        out.append((int(mask.sum()), i, mask, p))
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def cluster_t_and_highlight(t_obs_tf, mask):
    """Mean t over cluster channels; TF highlight = any channel in cluster.

    t_obs_tf, mask: (n_times, n_freq, n_chan)
    returns t_map (n_freq, n_time), highlight (n_freq, n_time), n_ch
    """
    ch = mask.any(axis=(0, 1))
    if not ch.any():
        t_map = t_obs_tf.mean(axis=-1)
        n_ch = t_obs_tf.shape[-1]
    else:
        t_map = t_obs_tf[:, :, ch].mean(axis=-1)
        n_ch = int(ch.sum())
    highlight = mask.any(axis=2)  # (n_t, n_f)
    return t_map.T, highlight.T, n_ch  # (n_f, n_t)


def tf_extent(times, freqs):
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    df = float(np.median(np.diff(freqs))) if len(freqs) > 1 else 0.0
    return (
        times[0] - dt / 2,
        times[-1] + dt / 2,
        freqs[0] - df / 2,
        freqs[-1] + df / 2,
    )


def cluster_ranges(times, freqs, highlight_ft):
    """highlight_ft: (n_freq, n_time)."""
    t_any = highlight_ft.any(axis=0)
    f_any = highlight_ft.any(axis=1)
    ti = np.flatnonzero(t_any)
    fi = np.flatnonzero(f_any)
    t0, t1 = float(times[ti[0]]), float(times[ti[-1]])
    f0, f1 = float(freqs[fi[0]]), float(freqs[fi[-1]])
    return t0, t1, f0, f1


def plot_one(ax, t_ft, highlight, times, freqs, vlim, title):
    extent = tf_extent(times, freqs)
    norm = Normalize(vmin=-vlim, vmax=vlim)
    # faded background
    ax.imshow(
        t_ft,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="RdBu_r",
        norm=norm,
        interpolation="nearest",
        alpha=FADE,
    )
    # opaque cluster region
    if highlight is not None and highlight.any():
        ax.imshow(
            masked_where(~highlight, t_ft),
            aspect="auto",
            origin="lower",
            extent=extent,
            cmap="RdBu_r",
            norm=norm,
            interpolation="nearest",
            alpha=1.0,
        )
        ax.contour(
            times,
            freqs,
            highlight.astype(float),
            levels=[0.5],
            colors="k",
            linewidths=0.9,
            origin="lower",
        )
    ax.axvline(0, color="#272727", lw=0.6)
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    return ax.images[-1] if ax.images else None


def plot_contrast(fname, title, cluster_dir, fig_dir, times, freqs):
    path = cluster_dir / fname
    if not path.is_file():
        print("skip missing", path)
        return
    z = np.load(path, allow_pickle=True)
    t_obs_tf = np.asarray(z["t_obs_tf"], dtype=float)  # (n_t, n_f, n_ch)
    found = sig_clusters(z)
    stem_base = fig_dir / fname.replace(".npz", "")

    if not found:
        t_ft = t_obs_tf.mean(axis=-1).T
        vlim = float(np.nanmax(np.abs(t_ft))) or 1.0
        fig, ax = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
        im = plot_one(ax, t_ft, None, times, freqs, vlim, f"{title} | n.s. (p ≥ {ALPHA})")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Mean t", fontsize=7)
        cbar.ax.tick_params(labelsize=6)
        save_pub(fig, stem_base)
        plt.close(fig)
        print("wrote", stem_base, "(n.s.)")
        return

    for rank, (size, idx, mask, p) in enumerate(found, start=1):
        t_ft, hl, n_ch = cluster_t_and_highlight(t_obs_tf, mask)
        t0, t1, f0, f1 = cluster_ranges(times, freqs, hl)
        vlim = float(np.nanmax(np.abs(t_ft))) or 1.0
        sign = "pos" if float(t_ft[hl].mean()) >= 0 else "neg"
        subtitle = (
            f"{title} {sign} cluster {rank} | p={p:.4f} | "
            f"{t0 * 1e3:.0f}–{t1 * 1e3:.0f} ms | {f0:.0f}–{f1:.0f} Hz | "
            f"{n_ch} ch | {size} pts"
        )
        fig, ax = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
        im = plot_one(ax, t_ft, hl, times, freqs, vlim, subtitle)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Mean t", fontsize=7)
        cbar.ax.tick_params(labelsize=6)
        stem = stem_base if len(found) == 1 else Path(f"{stem_base}_c{rank}")
        save_pub(fig, stem)
        plt.close(fig)
        print("wrote", stem)


def main() -> None:
    mpl.use("Agg")
    dirs = ensure_stage_dirs("expectation", "tf")
    cluster_dir = dirs["results"] / "cluster"
    fig_dir = dirs["figures"] / "cluster"
    meta_path = cluster_dir / "meta.npz"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}; run compute_tfr_cluster.py first")
    meta = np.load(meta_path, allow_pickle=True)
    times = np.asarray(meta["times"], dtype=float)
    freqs = np.asarray(meta["freqs"], dtype=float)
    for fname, title in CONTRASTS:
        plot_contrast(fname, title, cluster_dir, fig_dir, times, freqs)


if __name__ == "__main__":
    main()
