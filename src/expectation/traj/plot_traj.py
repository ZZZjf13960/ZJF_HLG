"""Plot expectation state-space trajectories: PCA paths + distance/speed curves.

Prefer conda base. Run:
  python src/expectation/traj/plot_traj.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.paths import ensure_stage_dirs  # noqa: E402
from utils.traj import gaussian_smooth_1d  # noqa: E402

ALPHA = 0.05
COLORS = {"MDD": "#d62728", "HC": "#1f77b4"}
COND_COLORS = {"pos": "#2ca02c", "neg": "#9467bd"}
SMOOTH_MS = 10.0
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)


def save_pub(fig, stem: Path, dpi: int = 300) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def load_sig_mask(path: Path, n_times: int) -> np.ndarray:
    if not path.is_file():
        return np.zeros(n_times, dtype=bool)
    z = np.load(path, allow_pickle=True)
    n = int(z["n_clusters"])
    pvals = np.asarray(z["pvals"], dtype=float)
    mask = np.zeros(n_times, dtype=bool)
    for i in range(n):
        if pvals[i] < ALPHA:
            m = np.asarray(z[f"mask_{i}"], dtype=bool)
            mask |= m.reshape(-1)[:n_times]
    return mask


def shade_mask(ax, times, mask, color, alpha=0.18):
    if not np.any(mask):
        return
    y0, y1 = ax.get_ylim()
    ax.fill_between(times, y0, y1, where=mask, color=color, alpha=alpha, linewidth=0)


def _pc_line(ax, traj: np.ndarray, times: np.ndarray, color: str, lw: float = 1.6):
    """Plot PC1–PC2 path with time colormap."""
    pts = traj[:, :2]
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    norm = mpl.colors.Normalize(vmin=float(times[0]), vmax=float(times[-1]))
    lc = LineCollection(segs, cmap="viridis", norm=norm, linewidths=lw, alpha=0.9)
    lc.set_array(times[:-1])
    ax.add_collection(lc)
    ax.scatter(pts[0, 0], pts[0, 1], s=18, c="0.2", zorder=3, label="start")
    ax.scatter(pts[-1, 0], pts[-1, 1], s=18, facecolors="none", edgecolors=color, lw=1.2, zorder=3)
    pad = 0.08
    xr = pts[:, 0].max() - pts[:, 0].min()
    yr = pts[:, 1].max() - pts[:, 1].min()
    span = max(xr, yr, 0.1)
    cx = (pts[:, 0].max() + pts[:, 0].min()) / 2
    cy = (pts[:, 1].max() + pts[:, 1].min()) / 2
    ax.set_xlim(cx - span / 2 * (1 + pad), cx + span / 2 * (1 + pad))
    ax.set_ylim(cy - span / 2 * (1 + pad), cy + span / 2 * (1 + pad))
    ax.set_aspect("equal", adjustable="box")
    return lc


def plot_pc_trajectories(times, pca, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=150)
    panels = (
        ("MDD", pca["mdd_pc_pos_mean"], pca["mdd_pc_neg_mean"]),
        ("HC", pca["hc_pc_pos_mean"], pca["hc_pc_neg_mean"]),
    )
    for ax, (lab, pos_mu, neg_mu) in zip(axes, panels):
        _pc_line(ax, pos_mu, times, COND_COLORS["pos"])
        _pc_line(ax, neg_mu, times, COND_COLORS["neg"], lw=1.4)
        ax.plot([], [], color=COND_COLORS["pos"], lw=1.4, label="Positive")
        ax.plot([], [], color=COND_COLORS["neg"], lw=1.4, label="Negative")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(f"{lab} group mean")
        ax.legend(loc="best", fontsize=7)
    evr = np.asarray(pca["explained_variance_ratio"])
    fig.suptitle(
        f"Expectation state-space trajectories (PC1={evr[0]:.1%}, PC2={evr[1]:.1%})",
        y=1.02,
        fontsize=9,
    )
    fig.tight_layout()
    save_pub(fig, fig_dir / "traj_pc2d")
    print(f"saved -> {fig_dir / 'traj_pc2d.png'}")


def plot_distance(times, mdd_d, hc_d, mdd_sig, hc_sig, grp_sig, fig_dir: Path) -> None:
    mdd_mu = mdd_d.mean(0)
    hc_mu = hc_d.mean(0)
    mdd_sem = mdd_d.std(0, ddof=1) / np.sqrt(mdd_d.shape[0])
    hc_sem = hc_d.std(0, ddof=1) / np.sqrt(hc_d.shape[0])
    fig, ax = plt.subplots(figsize=(5.2, 2.8), dpi=150)
    ax.axvline(0.0, color="0.75", ls=":", lw=0.7, zorder=0)
    shade_mask(ax, times, mdd_sig, COLORS["MDD"], alpha=0.12)
    shade_mask(ax, times, hc_sig, COLORS["HC"], alpha=0.12)
    shade_mask(ax, times, grp_sig, "0.35", alpha=0.15)
    ax.plot(times, mdd_mu, color=COLORS["MDD"], lw=1.4, label=f"MDD (n={mdd_d.shape[0]})")
    ax.fill_between(times, mdd_mu - mdd_sem, mdd_mu + mdd_sem, color=COLORS["MDD"], alpha=0.2)
    ax.plot(times, hc_mu, color=COLORS["HC"], lw=1.4, label=f"HC (n={hc_d.shape[0]})")
    ax.fill_between(times, hc_mu - hc_sem, hc_mu + hc_sem, color=COLORS["HC"], alpha=0.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Condition distance d(t)")
    ax.set_xlim(float(times[0]), float(times[-1]))
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("Pos–neg centroid separation (z-scored channel space)")
    fig.tight_layout()
    save_pub(fig, fig_dir / "traj_distance")
    print(f"saved -> {fig_dir / 'traj_distance.png'}")


def plot_speed(times, mdd_sp, mdd_sn, hc_sp, hc_sn, sfreq, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=150, sharey=True)
    panels = (
        ("MDD", mdd_sp, mdd_sn),
        ("HC", hc_sp, hc_sn),
    )
    ymax = 0.0
    curves = []
    for _, sp, sn in panels:
        curves.extend([sp.mean(0), sn.mean(0)])
    ymax = max(float(np.max(c)) for c in curves) * 1.15
    for ax, (lab, sp, sn) in zip(axes, panels):
        sp_mu = gaussian_smooth_1d(sp.mean(0), sfreq, SMOOTH_MS)
        sn_mu = gaussian_smooth_1d(sn.mean(0), sfreq, SMOOTH_MS)
        sp_sem = sp.std(0, ddof=1) / np.sqrt(sp.shape[0])
        sn_sem = sn.std(0, ddof=1) / np.sqrt(sn.shape[0])
        ax.axvline(0.0, color="0.75", ls=":", lw=0.7, zorder=0)
        ax.plot(times, sp_mu, color=COND_COLORS["pos"], lw=1.4, label="Positive")
        ax.fill_between(times, sp_mu - sp_sem, sp_mu + sp_sem, color=COND_COLORS["pos"], alpha=0.2)
        ax.plot(times, sn_mu, color=COND_COLORS["neg"], lw=1.4, label="Negative")
        ax.fill_between(times, sn_mu - sn_sem, sn_mu + sn_sem, color=COND_COLORS["neg"], alpha=0.2)
        ax.set_xlim(float(times[0]), float(times[-1]))
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Time (s)")
        ax.set_title(f"{lab} (n={sp.shape[0]})")
        ax.legend(loc="upper right", fontsize=7)
    axes[0].set_ylabel("Trajectory speed (/s)")
    fig.suptitle("Centroid speed in state space (smoothed for display)", y=1.02, fontsize=9)
    fig.tight_layout()
    save_pub(fig, fig_dir / "traj_speed")
    print(f"saved -> {fig_dir / 'traj_speed.png'}")


def main() -> None:
    dirs = ensure_stage_dirs("expectation", "traj")
    res, fig_dir = dirs["results"], dirs["figures"]
    traj = np.load(res / "subject_traj.npz", allow_pickle=True)
    pca = np.load(res / "pca.npz", allow_pickle=True)
    meta = np.load(res / "meta.npz", allow_pickle=True)
    times = traj["times"]
    n_t = len(times)
    sfreq = float(meta["sfreq"])

    mdd_sig = load_sig_mask(res / "cluster_MDD_d_vs_base.npz", n_t)
    hc_sig = load_sig_mask(res / "cluster_HC_d_vs_base.npz", n_t)
    grp_sig = load_sig_mask(res / "cluster_group_d.npz", n_t)

    plot_pc_trajectories(times, pca, fig_dir)
    plot_distance(times, traj["mdd_d"], traj["hc_d"], mdd_sig, hc_sig, grp_sig, fig_dir)
    plot_speed(
        times,
        traj["mdd_s_pos"],
        traj["mdd_s_neg"],
        traj["hc_s_pos"],
        traj["hc_s_neg"],
        sfreq,
        fig_dir,
    )


if __name__ == "__main__":
    main()
