"""Plot feedback TFR: whole-brain grand-average (2 groups × 4 conditions).

Prefer conda base. Run:
  python src/feedback/tf/plot_tfr_grand.py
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
from utils.tf import FB_COND_MARKERS  # noqa: E402

PANELS = tuple(
    (g, c, f"{g} {c}") for g in GROUPS for c in FB_COND_MARKERS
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
    }
)


def save_pub(fig, stem: Path, dpi: int = 300) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.png", dpi=dpi, bbox_inches="tight")


def load_brain_avg(avg_dir: Path, group: str, cond: str):
    path = avg_dir / f"{group}_{cond}.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    z = np.load(path, allow_pickle=True)
    power = np.asarray(z["power"], dtype=np.float64)
    times = np.asarray(z["times"], dtype=float)
    freqs = np.asarray(z["freqs"], dtype=float)
    # exclude subjects with any NaN in this condition
    keep = ~np.isnan(power).reshape(power.shape[0], -1).any(axis=1)
    power = power[keep]
    return power.mean(axis=(0, 1)), times, freqs, int(power.shape[0])


def main() -> None:
    mpl.use("Agg")
    dirs = ensure_stage_dirs("feedback", "tf")
    avg_dir = dirs["results"] / "subject_avg"
    fig_dir = dirs["figures"]

    maps, ns = {}, {}
    times = freqs = None
    for g, cond, label in PANELS:
        data, times, freqs, n = load_brain_avg(avg_dir, g, cond)
        maps[label] = data
        ns[label] = n

    vlim = 0.15
    fig, axes = plt.subplots(
        2, 4, figsize=(11.5, 5.4), sharex=True, sharey=True, constrained_layout=True,
    )
    im = None
    for ax, (_, _, label) in zip(axes.ravel(), PANELS):
        im = ax.imshow(
            maps[label], aspect="auto", origin="lower",
            extent=(times[0], times[-1], freqs[0], freqs[-1]),
            cmap="viridis", vmin=-vlim, vmax=vlim, interpolation="nearest",
        )
        ax.axvline(0, color="#272727", lw=0.6)
        ax.set_title(f"{label} (n={ns[label]})", fontsize=7, loc="left")

    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency (Hz)")
    for ax in axes[-1, :]:
        ax.set_xlabel("Time (s)")

    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cbar.set_label("Power (logratio)", fontsize=7)
    fig.suptitle("Feedback TFR — whole-brain average", fontsize=9, x=0.02, ha="left")
    stem = fig_dir / "tfr_grand_brain_avg"
    save_pub(fig, stem)
    plt.close(fig)
    print("wrote", stem)


if __name__ == "__main__":
    main()
