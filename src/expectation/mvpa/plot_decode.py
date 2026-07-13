"""Plot expectation ERP MVPA: group + subject-level AUC(t).

Prefer conda base. Run:
  python src/expectation/mvpa/plot_decode.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.paths import ensure_stage_dirs  # noqa: E402

ALPHA = 0.05
COLORS = {"MDD": "#d62728", "HC": "#1f77b4"}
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


def _ylim_from(*arrays, lo=0.35, hi=0.75):
    vals = np.concatenate([np.asarray(a).ravel() for a in arrays])
    return float(min(vals.min(), lo)), float(max(vals.max(), hi))


def plot_group(times, mdd, hc, mdd_sig, hc_sig, grp_sig, fig_dir: Path) -> None:
    mdd_mu = mdd.mean(0)
    hc_mu = hc.mean(0)
    mdd_sem = mdd.std(0, ddof=1) / np.sqrt(mdd.shape[0])
    hc_sem = hc.std(0, ddof=1) / np.sqrt(hc.shape[0])
    fig, ax = plt.subplots(figsize=(5.2, 2.8), dpi=150)
    ax.axhline(0.5, color="0.55", ls="--", lw=0.8, zorder=0)
    ax.axvline(0.0, color="0.75", ls=":", lw=0.7, zorder=0)
    ax.set_ylim(*_ylim_from(mdd_mu - mdd_sem, mdd_mu + mdd_sem, hc_mu - hc_sem, hc_mu + hc_sem))
    shade_mask(ax, times, mdd_sig, COLORS["MDD"], alpha=0.12)
    shade_mask(ax, times, hc_sig, COLORS["HC"], alpha=0.12)
    shade_mask(ax, times, grp_sig, "0.35", alpha=0.15)
    ax.plot(times, mdd_mu, color=COLORS["MDD"], lw=1.4, label=f"MDD (n={mdd.shape[0]})")
    ax.fill_between(times, mdd_mu - mdd_sem, mdd_mu + mdd_sem, color=COLORS["MDD"], alpha=0.2)
    ax.plot(times, hc_mu, color=COLORS["HC"], lw=1.4, label=f"HC (n={hc.shape[0]})")
    ax.fill_between(times, hc_mu - hc_sem, hc_mu + hc_sem, color=COLORS["HC"], alpha=0.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("AUC")
    ax.set_xlim(float(times[0]), float(times[-1]))
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("Expectation valence decoding (pos vs neg)")
    fig.tight_layout()
    save_pub(fig, fig_dir / "decode_group_main")
    print(f"saved → {fig_dir / 'decode_group_main.png'}")


def plot_subjects_spaghetti(times, mdd, hc, fig_dir: Path) -> None:
    """Individual AUC curves (thin) + group mean (thick), one panel per group."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=150, sharey=True)
    panels = (("MDD", mdd), ("HC", hc))
    ymin, ymax = _ylim_from(mdd, hc, lo=0.3, hi=0.8)
    for ax, (lab, X) in zip(axes, panels):
        color = COLORS[lab]
        for i in range(X.shape[0]):
            ax.plot(times, X[i], color=color, lw=0.5, alpha=0.25)
        ax.plot(times, X.mean(0), color=color, lw=1.8, label="mean")
        ax.axhline(0.5, color="0.55", ls="--", lw=0.8)
        ax.axvline(0.0, color="0.75", ls=":", lw=0.7)
        ax.set_xlim(float(times[0]), float(times[-1]))
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("Time (s)")
        ax.set_title(f"{lab} subjects (n={X.shape[0]})")
        ax.legend(loc="upper right", fontsize=7)
    axes[0].set_ylabel("AUC")
    fig.suptitle("Subject-level decoding", y=1.02, fontsize=9)
    fig.tight_layout()
    save_pub(fig, fig_dir / "decode_subjects_spaghetti")
    print(f"saved → {fig_dir / 'decode_subjects_spaghetti.png'}")


def plot_subjects_heatmap(times, mdd, hc, mdd_ids, hc_ids, fig_dir: Path) -> None:
    """Subjects × time AUC heatmaps, rows sorted by mean post-stimulus AUC."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.2), dpi=150, sharex=True)
    t_post = times >= 0
    for ax, lab, X, ids in (
        (axes[0], "MDD", mdd, mdd_ids),
        (axes[1], "HC", hc, hc_ids),
    ):
        order = np.argsort(X[:, t_post].mean(1))[::-1]
        Xo = X[order]
        ido = np.asarray(ids, dtype=object)[order]
        im = ax.imshow(
            Xo,
            aspect="auto",
            origin="upper",
            cmap="viridis",
            vmin=0.35,
            vmax=0.65,
            extent=[float(times[0]), float(times[-1]), Xo.shape[0] - 0.5, -0.5],
            interpolation="nearest",
        )
        ax.axvline(0.0, color="w", ls=":", lw=0.7)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Subject (sorted)")
        ax.set_title(f"{lab} (n={X.shape[0]})")
        step = max(1, Xo.shape[0] // 8)
        yticks = np.arange(0, Xo.shape[0], step)
        ax.set_yticks(yticks)
        ax.set_yticklabels([str(ido[i]) for i in yticks], fontsize=5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="AUC")
    fig.suptitle("Subject-level decoding (heatmap)", y=1.01, fontsize=9)
    fig.tight_layout()
    save_pub(fig, fig_dir / "decode_subjects_heatmap")
    print(f"saved → {fig_dir / 'decode_subjects_heatmap.png'}")


def plot_subjects_individual(times, X, ids, group: str, fig_dir: Path, ncols: int = 6) -> None:
    """One small panel per subject AUC curve."""
    n = X.shape[0]
    ids = np.asarray(ids, dtype=object)
    nrows = int(np.ceil(n / ncols))
    ymin, ymax = _ylim_from(X, lo=0.25, hi=0.85)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(ncols * 1.35, nrows * 1.15), dpi=120, sharex=True, sharey=True
    )
    axes = np.atleast_1d(axes).ravel()
    color = COLORS[group]
    for i, ax in enumerate(axes):
        if i >= n:
            ax.axis("off")
            continue
        ax.axhline(0.5, color="0.6", ls="--", lw=0.6)
        ax.axvline(0.0, color="0.75", ls=":", lw=0.5)
        ax.plot(times, X[i], color=color, lw=0.9)
        ax.set_title(str(ids[i]), fontsize=6, pad=1)
        ax.set_xlim(float(times[0]), float(times[-1]))
        ax.set_ylim(ymin, ymax)
        ax.tick_params(labelsize=5, length=2)
        if i % ncols == 0:
            ax.set_ylabel("AUC", fontsize=6)
        if i >= n - ncols:
            ax.set_xlabel("Time (s)", fontsize=6)
    fig.suptitle(f"{group} individual AUC", fontsize=9)
    fig.tight_layout()
    stem = fig_dir / f"decode_subjects_individual_{group}"
    save_pub(fig, stem)
    print(f"saved → {stem}.png")


def main() -> None:
    dirs = ensure_stage_dirs("expectation", "mvpa")
    res, fig_dir = dirs["results"], dirs["figures"]
    scores = np.load(res / "subject_scores.npz", allow_pickle=True)
    times = scores["times"]
    mdd, hc = scores["mdd_scores"], scores["hc_scores"]
    mdd_ids, hc_ids = scores["mdd_ids"], scores["hc_ids"]
    n_t = len(times)
    mdd_sig = load_sig_mask(res / "cluster_MDD_vs_chance.npz", n_t)
    hc_sig = load_sig_mask(res / "cluster_HC_vs_chance.npz", n_t)
    grp_sig = load_sig_mask(res / "cluster_group_main.npz", n_t)

    plot_group(times, mdd, hc, mdd_sig, hc_sig, grp_sig, fig_dir)
    plot_subjects_spaghetti(times, mdd, hc, fig_dir)
    plot_subjects_heatmap(times, mdd, hc, mdd_ids, hc_ids, fig_dir)
    plot_subjects_individual(times, mdd, mdd_ids, "MDD", fig_dir)
    plot_subjects_individual(times, hc, hc_ids, "HC", fig_dir)


if __name__ == "__main__":
    main()
