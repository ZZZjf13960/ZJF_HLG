"""Plot expectation TFR: whole-brain grand-average power (2 groups × 2 conds).

Reads subject_avg/{MDD,HC}_{pos,neg}.npz → mean over subjects & channels
→ 2×2 time–frequency panels (logratio power).

Prefer conda base. Run:
  python src/expectation/tf/plot_tfr_grand.py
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

from config.paths import GROUPS, ensure_stage_dirs  # noqa: E402
from utils.tf import COND_MARKERS  # noqa: E402

PANELS = (
    ("MDD", "pos", "MDD pos"),
    ("MDD", "neg", "MDD neg"),
    ("HC", "pos", "HC pos"),
    ("HC", "neg", "HC neg"),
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


def save_pub(fig, stem: Path, dpi: int = 600) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{stem}.tiff", dpi=dpi, bbox_inches="tight")


def load_brain_avg(avg_dir: Path, group: str, cond: str):
    """Return (freq×time) grand mean: subjects → channels → (n_f, n_t)."""
    path = avg_dir / f"{group}_{cond}.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    z = np.load(path, allow_pickle=True)
    # power: (n_subj, n_ch, n_freq, n_time)
    power = np.asarray(z["power"], dtype=np.float64)
    times = np.asarray(z["times"], dtype=float)
    freqs = np.asarray(z["freqs"], dtype=float)
    grand = power.mean(axis=(0, 1))  # (n_freq, n_time)
    return grand, times, freqs, int(power.shape[0])


def main() -> None:
    mpl.use("Agg")
    dirs = ensure_stage_dirs("expectation", "tf")
    avg_dir = dirs["results"] / "subject_avg"
    fig_dir = dirs["figures"]

    maps = {}
    times = freqs = None
    ns = {}
    for g, cond, label in PANELS:
        if cond not in COND_MARKERS or g not in GROUPS:
            raise ValueError(f"unknown panel {g} {cond}")
        data, times, freqs, n = load_brain_avg(avg_dir, g, cond)
        maps[label] = data
        ns[label] = n

    vmax = max(float(np.nanmax(np.abs(v))) for v in maps.values()) or 1.0
    # shared symmetric scale around 0 (logratio)
    vlim = vmax

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.2, 5.4),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    im = None
    for ax, (_, _, label) in zip(axes.ravel(), PANELS):
        im = ax.imshow(
            maps[label],
            aspect="auto",
            origin="lower",
            extent=(times[0], times[-1], freqs[0], freqs[-1]),
            cmap="RdBu_r",
            vmin=-vlim,
            vmax=vlim,
            interpolation="nearest",
        )
        ax.axvline(0, color="#272727", lw=0.6)
        ax.set_title(f"{label} (n={ns[label]})", fontsize=8, loc="left")

    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency (Hz)")
    for ax in axes[-1, :]:
        ax.set_xlabel("Time (s)")

    cbar = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.02)
    cbar.set_label("Power (logratio)", fontsize=7)
    cbar.ax.tick_params(labelsize=6)

    fig.suptitle(
        "Expectation TFR — whole-brain average",
        fontsize=9,
        x=0.02,
        ha="left",
    )

    stem = fig_dir / "tfr_grand_brain_avg"
    save_pub(fig, stem)
    plt.close(fig)
    print("wrote", stem)


if __name__ == "__main__":
    main()
