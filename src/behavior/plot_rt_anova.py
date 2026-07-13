"""Plot behavioral RT: Group × Choice (read ANOVA results only).

Prefer conda ZJF_BBAA:
  conda activate ZJF_BBAA
  python src/behavior/plot_rt_anova.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.paths import FIGURES, RESULTS  # noqa: E402

RES = RESULTS / "behavior"
FIG = FIGURES / "behavior"
COLORS = {"MDD": "#d62728", "HC": "#1f77b4"}
CHOICE_ORDER = ("positive", "negative")
CHOICE_LABEL = {"positive": "Positive", "negative": "Negative"}
GROUP_ORDER = ("HC", "MDD")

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


def _p_text(anova: pd.DataFrame) -> str:
    """Format pingouin mixed_anova table (Source, F, p_unc)."""
    label = {
        "group": "Group",
        "choice": "Choice",
        "Interaction": "Group × Choice",
    }
    pcol = "p_unc" if "p_unc" in anova.columns else "p-unc"
    lines = []
    for _, r in anova.iterrows():
        src = str(r["Source"])
        name = label.get(src, src)
        p = float(r[pcol])
        star = "*" if p < 0.05 else "n.s."
        lines.append(f"{name}: F={float(r['F']):.2f}, p={p:.3g} ({star})")
    return "\n".join(lines)


def plot_rt(means: pd.DataFrame, desc: pd.DataFrame, anova: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=150)
    x = np.arange(len(CHOICE_ORDER), dtype=float)
    width = 0.32
    offsets = {"HC": -width / 2, "MDD": width / 2}

    for grp in GROUP_ORDER:
        xs, ys, sems = [], [], []
        for i, ch in enumerate(CHOICE_ORDER):
            row = desc[(desc["group"] == grp) & (desc["choice"] == ch)]
            if row.empty:
                continue
            xs.append(x[i] + offsets[grp])
            ys.append(float(row["mean_rt_ms"].iloc[0]))
            sems.append(float(row["sem"].iloc[0]))
            # individual subject means
            pts = means[(means["group"] == grp) & (means["choice"] == ch)]["rt_mean"]
            jitter = np.random.default_rng(42).uniform(-0.06, 0.06, size=len(pts))
            ax.scatter(
                np.full(len(pts), x[i] + offsets[grp]) + jitter,
                pts,
                s=10,
                color=COLORS[grp],
                alpha=0.35,
                zorder=2,
                linewidths=0,
            )
        ax.bar(
            xs,
            ys,
            width=width,
            color=COLORS[grp],
            alpha=0.75,
            edgecolor="none",
            zorder=1,
            label=grp,
        )
        ax.errorbar(xs, ys, yerr=sems, fmt="none", ecolor="0.2", elinewidth=0.9, capsize=2, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([CHOICE_LABEL[c] for c in CHOICE_ORDER])
    ax.set_xlabel("Expectation choice")
    ax.set_ylabel("RT (ms)")
    ax.legend(loc="upper right")
    ax.text(
        0.02,
        0.98,
        _p_text(anova),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7,
        family="monospace",
        linespacing=1.35,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    means = pd.read_csv(RES / "rt_subject_means.csv")
    desc = pd.read_csv(RES / "rt_descriptives.csv")
    anova = pd.read_csv(RES / "rt_anova.csv")
    out = FIG / "rt_group_x_choice.png"
    plot_rt(means, desc, anova, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
