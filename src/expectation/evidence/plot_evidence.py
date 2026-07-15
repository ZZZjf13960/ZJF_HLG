"""Plot expectation classifier evidence: condition + separation trajectories.

Prefer conda base. Run:
  python src/expectation/evidence/plot_evidence.py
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
COND_COLORS = {"pos": "#2ca02c", "neg": "#9467bd"}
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


def _ylim_sym(*arrays, pad=0.15):
    vals = np.concatenate([np.asarray(a).ravel() for a in arrays])
    lim = float(max(abs(vals.min()), abs(vals.max()), 0.05))
    lim *= 1 + pad
    return -lim, lim


def plot_conditions(times, mdd_pos, mdd_neg, hc_pos, hc_neg, pos_sig, neg_sig, fig_dir: Path) -> None:
    """Group-wise positive/negative evidence trajectories."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), dpi=150, sharey=True)
    panels = (
        ("MDD", mdd_pos, mdd_neg),
        ("HC", hc_pos, hc_neg),
    )
    ymin, ymax = _ylim_sym(mdd_pos, mdd_neg, hc_pos, hc_neg)
    for ax, (lab, ep, en) in zip(axes, panels):
        ep_mu, en_mu = ep.mean(0), en.mean(0)
        ep_sem = ep.std(0, ddof=1) / np.sqrt(ep.shape[0])
        en_sem = en.std(0, ddof=1) / np.sqrt(en.shape[0])
        ax.set_ylim(ymin, ymax)
        if lab == "MDD":
            shade_mask(ax, times, pos_sig, "0.35", alpha=0.12)
            shade_mask(ax, times, neg_sig, "0.35", alpha=0.12)
        ax.axhline(0.0, color="0.55", ls="--", lw=0.8, zorder=0)
        ax.axvline(0.0, color="0.75", ls=":", lw=0.7, zorder=0)
        ax.plot(times, ep_mu, color=COND_COLORS["pos"], lw=1.4, label="Positive")
        ax.fill_between(times, ep_mu - ep_sem, ep_mu + ep_sem, color=COND_COLORS["pos"], alpha=0.2)
        ax.plot(times, en_mu, color=COND_COLORS["neg"], lw=1.4, label="Negative")
        ax.fill_between(times, en_mu - en_sem, en_mu + en_sem, color=COND_COLORS["neg"], alpha=0.2)
        ax.set_xlabel("Time (s)")
        ax.set_title(f"{lab} (n={ep.shape[0]})")
        ax.set_xlim(float(times[0]), float(times[-1]))
        ax.legend(loc="upper right", fontsize=7)
    axes[0].set_ylabel("Decision value")
    fig.suptitle("Expectation evidence by condition (pos vs neg)", y=1.02, fontsize=9)
    fig.tight_layout()
    save_pub(fig, fig_dir / "evidence_conditions")
    print(f"saved → {fig_dir / 'evidence_conditions.png'}")


def plot_sep(times, mdd_sep, hc_sep, mdd_sig, hc_sig, grp_sig, fig_dir: Path) -> None:
    """Separation trajectory (ev_pos - ev_neg) by group."""
    mdd_mu = mdd_sep.mean(0)
    hc_mu = hc_sep.mean(0)
    mdd_sem = mdd_sep.std(0, ddof=1) / np.sqrt(mdd_sep.shape[0])
    hc_sem = hc_sep.std(0, ddof=1) / np.sqrt(hc_sep.shape[0])
    ymin, ymax = _ylim_sym(mdd_mu - mdd_sem, mdd_mu + mdd_sem, hc_mu - hc_sem, hc_mu + hc_sem)
    fig, ax = plt.subplots(figsize=(5.2, 2.8), dpi=150)
    ax.set_ylim(ymin, ymax)
    ax.axhline(0.0, color="0.55", ls="--", lw=0.8, zorder=0)
    ax.axvline(0.0, color="0.75", ls=":", lw=0.7, zorder=0)
    shade_mask(ax, times, mdd_sig, COLORS["MDD"], alpha=0.12)
    shade_mask(ax, times, hc_sig, COLORS["HC"], alpha=0.12)
    shade_mask(ax, times, grp_sig, "0.35", alpha=0.15)
    ax.plot(times, mdd_mu, color=COLORS["MDD"], lw=1.4, label=f"MDD (n={mdd_sep.shape[0]})")
    ax.fill_between(times, mdd_mu - mdd_sem, mdd_mu + mdd_sem, color=COLORS["MDD"], alpha=0.2)
    ax.plot(times, hc_mu, color=COLORS["HC"], lw=1.4, label=f"HC (n={hc_sep.shape[0]})")
    ax.fill_between(times, hc_mu - hc_sem, hc_mu + hc_sem, color=COLORS["HC"], alpha=0.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Separation (pos − neg)")
    ax.set_xlim(float(times[0]), float(times[-1]))
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("Expectation evidence separation")
    fig.tight_layout()
    save_pub(fig, fig_dir / "evidence_sep_group")
    print(f"saved → {fig_dir / 'evidence_sep_group.png'}")


def plot_sep_spaghetti(times, mdd_sep, hc_sep, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=150, sharey=True)
    ymin, ymax = _ylim_sym(mdd_sep, hc_sep)
    for ax, (lab, X) in zip(axes, (("MDD", mdd_sep), ("HC", hc_sep))):
        color = COLORS[lab]
        for i in range(X.shape[0]):
            ax.plot(times, X[i], color=color, lw=0.5, alpha=0.25)
        ax.plot(times, X.mean(0), color=color, lw=1.8, label="mean")
        ax.axhline(0.0, color="0.55", ls="--", lw=0.8)
        ax.axvline(0.0, color="0.75", ls=":", lw=0.7)
        ax.set_xlim(float(times[0]), float(times[-1]))
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("Time (s)")
        ax.set_title(f"{lab} (n={X.shape[0]})")
        ax.legend(loc="upper right", fontsize=7)
    axes[0].set_ylabel("Separation")
    fig.suptitle("Subject-level evidence separation", y=1.02, fontsize=9)
    fig.tight_layout()
    save_pub(fig, fig_dir / "evidence_sep_spaghetti")
    print(f"saved → {fig_dir / 'evidence_sep_spaghetti.png'}")


def main() -> None:
    dirs = ensure_stage_dirs("expectation", "evidence")
    res, fig_dir = dirs["results"], dirs["figures"]
    ev = np.load(res / "subject_evidence.npz", allow_pickle=True)
    times = ev["times"]
    n_t = len(times)
    mdd_pos, mdd_neg = ev["mdd_ev_pos"], ev["mdd_ev_neg"]
    hc_pos, hc_neg = ev["hc_ev_pos"], ev["hc_ev_neg"]
    mdd_sep, hc_sep = ev["mdd_sep"], ev["hc_sep"]
    pos_sig = load_sig_mask(res / "cluster_group_ev_pos.npz", n_t)
    neg_sig = load_sig_mask(res / "cluster_group_ev_neg.npz", n_t)
    mdd_sig = load_sig_mask(res / "cluster_MDD_sep_vs0.npz", n_t)
    hc_sig = load_sig_mask(res / "cluster_HC_sep_vs0.npz", n_t)
    grp_sig = load_sig_mask(res / "cluster_group_sep.npz", n_t)

    plot_conditions(times, mdd_pos, mdd_neg, hc_pos, hc_neg, pos_sig, neg_sig, fig_dir)
    plot_sep(times, mdd_sep, hc_sep, mdd_sig, hc_sig, grp_sig, fig_dir)
    plot_sep_spaghetti(times, mdd_sep, hc_sep, fig_dir)


if __name__ == "__main__":
    main()
