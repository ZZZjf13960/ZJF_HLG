"""Plot positive-choice proportion by group (read compute results only).

Prefer conda ZJF_BBAA:
  conda activate ZJF_BBAA
  python src/behavior/plot_choice_prop.py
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


def _p_text(tests: pd.DataFrame) -> str:
    pcol = "p-val" if "p-val" in tests.columns else "p_val"
    label = {
        "HC_vs_MDD": "HC vs MDD",
        "HC_vs_chance": "HC vs 0.5",
        "MDD_vs_chance": "MDD vs 0.5",
    }
    lines = []
    for _, r in tests.iterrows():
        name = label.get(str(r["contrast"]), str(r["contrast"]))
        p = float(r[pcol])
        star = "*" if p < 0.05 else "n.s."
        lines.append(f"{name}: t={float(r['T']):.2f}, p={p:.3g} ({star})")
    return "\n".join(lines)


def plot_prop(prop: pd.DataFrame, desc: pd.DataFrame, tests: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 3.2), dpi=150)
    x = np.arange(len(GROUP_ORDER), dtype=float)
    rng = np.random.default_rng(42)

    ys, sems = [], []
    for i, grp in enumerate(GROUP_ORDER):
        row = desc[desc["group"] == grp].iloc[0]
        ys.append(float(row["mean_prop"]))
        sems.append(float(row["sem"]))
        pts = prop.loc[prop["group"] == grp, "prop_positive"].to_numpy()
        jitter = rng.uniform(-0.08, 0.08, size=len(pts))
        ax.scatter(
            np.full(len(pts), x[i]) + jitter,
            pts,
            s=12,
            color=COLORS[grp],
            alpha=0.4,
            zorder=2,
            linewidths=0,
        )
        ax.bar(
            x[i],
            ys[-1],
            width=0.55,
            color=COLORS[grp],
            alpha=0.75,
            edgecolor="none",
            zorder=1,
        )

    ax.errorbar(x, ys, yerr=sems, fmt="none", ecolor="0.2", elinewidth=0.9, capsize=3, zorder=3)
    ax.axhline(0.5, color="0.55", ls="--", lw=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(list(GROUP_ORDER))
    ax.set_ylabel("P(positive choice)")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Group")
    ax.text(
        0.02,
        0.98,
        _p_text(tests),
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
    prop = pd.read_csv(RES / "choice_prop_subject.csv")
    desc = pd.read_csv(RES / "choice_prop_descriptives.csv")
    tests = pd.read_csv(RES / "choice_prop_tests.csv")
    out = FIG / "choice_prop_group.png"
    plot_prop(prop, desc, tests, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
