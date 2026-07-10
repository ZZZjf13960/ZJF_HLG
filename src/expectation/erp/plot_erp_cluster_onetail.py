"""Plot one-tailed expectation ERP cluster results (Nature-style).

Same layout as plot_erp_cluster.py; reads results/expectation/erp/tail_{pos,neg}/
and writes figures/expectation/erp/tail_{pos,neg}/.

  tail=1  → positive effects
  tail=-1 → negative effects

Prefer conda base. Run:
  python src/expectation/erp/plot_erp_cluster_onetail.py
  python src/expectation/erp/plot_erp_cluster_onetail.py --tail 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.paths import ensure_stage_dirs  # noqa: E402
from utils.erp import _attach_1020_positions  # noqa: E402

ALPHA = 0.05
TAILS = (1, -1)
TAIL_DIR = {1: "tail_pos", -1: "tail_neg"}
TAIL_TAG = {1: "tail=+1", -1: "tail=−1"}
CONTRASTS = (
    ("cluster_MDD_pos_vs_neg.npz", "MDD pos−neg"),
    ("cluster_HC_pos_vs_neg.npz", "HC pos−neg"),
    ("cluster_valence_main.npz", "Valence main (pos−neg)"),
    ("cluster_group_main.npz", "Group main (MDD vs HC)"),
    ("cluster_interaction_pos_minus_neg.npz", "Interaction"),
)
COND_KEYS = (
    ("MDD pos", "mdd_pos"),
    ("MDD neg", "mdd_neg"),
    ("HC pos", "hc_pos"),
    ("HC neg", "hc_neg"),
)
PALETTE = {
    "mdd_pos": "#B64342",
    "mdd_neg": "#E9A6A1",
    "hc_pos": "#0F4D92",
    "hc_neg": "#3775BA",
    "shade": "#CFCECE",
    "ink": "#272727",
}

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


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tail",
        type=int,
        choices=(1, -1),
        default=None,
        help="Plot only this tail; default plots both",
    )
    return p.parse_args()


def save_pub(fig, stem: Path, dpi: int = 600) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{stem}.tiff", dpi=dpi, bbox_inches="tight")


def largest_sig_cluster(z, alpha: float = ALPHA):
    n = int(z["n_clusters"])
    pvals = np.asarray(z["pvals"], dtype=float)
    best = None
    for i in range(n):
        p = float(pvals[i])
        if p >= alpha:
            continue
        mask = np.asarray(z[f"mask_{i}"], dtype=bool)
        size = int(mask.sum())
        if best is None or size > best[0]:
            best = (size, mask, p)
    if best is None:
        return None
    _, mask, p = best
    return mask, p, mask.any(axis=1)


def time_window(times, t_bool):
    idx = np.flatnonzero(t_bool)
    return float(times[idx[0]]), float(times[idx[-1]])


def grand_traces(erps):
    return {lab: erps[k].mean(0).mean(1) * 1e6 for lab, k in COND_KEYS}


def condition_topos(erps, t_bool):
    return {lab: erps[k].mean(0)[t_bool].mean(0) * 1e6 for lab, k in COND_KEYS}


def t_topo(t_obs, t_bool):
    return np.asarray(t_obs, dtype=float)[t_bool].mean(0)


def make_info(ch_names):
    montage = mne.channels.make_standard_montage("standard_1020")
    std = {c.lower(): c for c in montage.ch_names}
    names = [std[c.lower()] for c in ch_names]
    info = mne.create_info(names, sfreq=250.0, ch_types="eeg")
    _attach_1020_positions(info, names)
    return info


def _draw_topo(ax, data, info, vlim, cmap="RdBu_r"):
    return mne.viz.plot_topomap(
        data,
        info,
        axes=ax,
        show=False,
        sensors=True,
        contours=4,
        cmap=cmap,
        vlim=(-vlim, vlim),
        outlines="head",
    )[0]


def plot_one(fname, title, res, fig_dir, erps, times, info):
    path = res / fname
    if not path.is_file():
        print("skip missing", path)
        return
    z = np.load(path, allow_pickle=True)
    found = largest_sig_cluster(z)
    traces = grand_traces(erps)
    colors = {lab: PALETTE[k] for lab, k in COND_KEYS}

    fig = plt.figure(figsize=(8.5, 4.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.45)
    ax = fig.add_subplot(gs[0, 0])
    for lab, y in traces.items():
        ax.plot(
            times,
            y,
            color=colors[lab],
            lw=1.2,
            ls="-" if "pos" in lab else "--",
            label=lab,
        )
    ax.axhline(0, color=PALETTE["ink"], lw=0.5)
    ax.axvline(0, color=PALETTE["ink"], lw=0.5)

    gs_t = gs[1, 0].subgridspec(1, 5, wspace=0.35)
    axes_t = [fig.add_subplot(gs_t[0, i]) for i in range(5)]

    if found is None:
        subtitle = "no significant cluster (p ≥ 0.05)"
        for a in axes_t:
            a.axis("off")
        axes_t[2].text(0.5, 0.5, "n.s.", ha="center", va="center")
    else:
        mask, p, t_bool = found
        t0, t1 = time_window(times, t_bool)
        ax.axvspan(t0, t1, color=PALETTE["shade"], alpha=0.45, lw=0, zorder=0)
        subtitle = f"largest cluster p={p:.3f}, {t0 * 1e3:.0f}–{t1 * 1e3:.0f} ms"

        cond = condition_topos(erps, t_bool)
        tmap = t_topo(z["t_obs"], t_bool)
        v_uv = max(float(np.nanmax(np.abs(v))) for v in cond.values()) or 1.0
        v_t = float(np.nanmax(np.abs(tmap))) or 1.0
        ims = []
        for ax_i, (lab, _) in zip(axes_t[:4], COND_KEYS):
            ims.append(_draw_topo(ax_i, cond[lab], info, v_uv))
            ax_i.set_title(lab, fontsize=7)
        im_t = _draw_topo(axes_t[4], tmap, info, v_t)
        axes_t[4].set_title("t-map", fontsize=7)
        c1 = fig.colorbar(ims[0], ax=axes_t[:4], fraction=0.04, pad=0.02)
        c1.set_label("µV", fontsize=6)
        c1.ax.tick_params(labelsize=5)
        c2 = fig.colorbar(im_t, ax=axes_t[4], fraction=0.08, pad=0.04)
        c2.set_label("t", fontsize=6)
        c2.ax.tick_params(labelsize=5)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (µV)")
    ax.set_title(f"{title}\n{subtitle}", fontsize=8, loc="left")
    ax.legend(loc="upper right", fontsize=6, ncol=2)

    stem = fig_dir / fname.replace(".npz", "")
    save_pub(fig, stem)
    plt.close(fig)
    print("wrote", stem)


def main() -> None:
    args = _parse_args()
    tails = (args.tail,) if args.tail is not None else TAILS
    mpl.use("Agg")
    dirs = ensure_stage_dirs("expectation", "erp")
    res_root, fig_root = dirs["results"], dirs["figures"]
    erps_path = res_root / "subject_erps.npz"
    if not erps_path.is_file():
        raise FileNotFoundError(
            f"Missing {erps_path}; run compute_cluster_onetail.py first"
        )
    erps = np.load(erps_path, allow_pickle=True)
    times = np.asarray(erps["times"], dtype=float)
    ch_names = [str(c) for c in erps["ch_names"]]
    info = make_info(ch_names)

    for tail in tails:
        res = res_root / TAIL_DIR[tail]
        fig_dir = fig_root / TAIL_DIR[tail]
        if not res.is_dir():
            print("skip missing dir", res)
            continue
        tag = TAIL_TAG[tail]
        for fname, title in CONTRASTS:
            plot_one(
                fname,
                f"{title} ({tag})",
                res,
                fig_dir,
                erps,
                times,
                info,
            )


if __name__ == "__main__":
    main()
