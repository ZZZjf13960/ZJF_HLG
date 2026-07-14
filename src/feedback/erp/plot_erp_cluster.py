"""Plot feedback ERP cluster results (Nature-style).

Two factor panels (congruency / feedback valence). For each contrast:
  - ERP: channel-averaged 2 groups × 2 folded conditions; shade = significant times
  - Topo (µV): four folded conditions mean over shaded times
  - Topo (t): mean t_obs over shaded times

Prefer conda base. Run: python src/feedback/erp/plot_erp_cluster.py
"""

from __future__ import annotations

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

# (fname, title, erps_dict_keys for 4 traces)
CONG_KEYS = (
    ("MDD cong", "mdd_cong"),
    ("MDD conf", "mdd_conf"),
    ("HC cong", "hc_cong"),
    ("HC conf", "hc_conf"),
)
FB_KEYS = (
    ("MDD fb+", "mdd_fb_pos"),
    ("MDD fb−", "mdd_fb_neg"),
    ("HC fb+", "hc_fb_pos"),
    ("HC fb−", "hc_fb_neg"),
)
CONTRASTS = (
    ("cluster_MDD_cong_vs_conf.npz", "MDD cong−conf", CONG_KEYS),
    ("cluster_HC_cong_vs_conf.npz", "HC cong−conf", CONG_KEYS),
    ("cluster_congruency_main.npz", "Congruency main", CONG_KEYS),
    ("cluster_group_main_cong.npz", "Group main (cong)", CONG_KEYS),
    ("cluster_interaction_cong_minus_conf.npz", "Interaction cong", CONG_KEYS),
    ("cluster_MDD_fbpos_vs_fbneg.npz", "MDD fb+−fb−", FB_KEYS),
    ("cluster_HC_fbpos_vs_fbneg.npz", "HC fb+−fb−", FB_KEYS),
    ("cluster_fb_valence_main.npz", "FB valence main", FB_KEYS),
    ("cluster_group_main_fb.npz", "Group main (fb)", FB_KEYS),
    ("cluster_interaction_fbpos_minus_fbneg.npz", "Interaction fb", FB_KEYS),
)
PALETTE = {
    "mdd_cong": "#B64342",
    "mdd_conf": "#E9A6A1",
    "hc_cong": "#0F4D92",
    "hc_conf": "#3775BA",
    "mdd_fb_pos": "#B64342",
    "mdd_fb_neg": "#E9A6A1",
    "hc_fb_pos": "#0F4D92",
    "hc_fb_neg": "#3775BA",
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


def save_pub(fig, stem: Path, dpi: int = 300) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.png", dpi=dpi, bbox_inches="tight")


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


def fold_erps(raw) -> dict[str, np.ndarray]:
    """Fold four markers → cong/conf and fb_pos/fb_neg per group."""
    out = {}
    for g, p in (("MDD", "mdd"), ("HC", "hc")):
        c188, c189 = raw[f"{p}_c188"], raw[f"{p}_c189"]
        c198, c199 = raw[f"{p}_c198"], raw[f"{p}_c199"]
        out[f"{p}_cong"] = 0.5 * (c188 + c199)
        out[f"{p}_conf"] = 0.5 * (c189 + c198)
        out[f"{p}_fb_pos"] = 0.5 * (c188 + c198)
        out[f"{p}_fb_neg"] = 0.5 * (c189 + c199)
    return out


def make_info(ch_names):
    montage = mne.channels.make_standard_montage("standard_1020")
    std = {c.lower(): c for c in montage.ch_names}
    names = [std[c.lower()] for c in ch_names]
    info = mne.create_info(names, sfreq=200.0, ch_types="eeg")
    _attach_1020_positions(info, names)
    return info


def _draw_topo(ax, data, info, vlim, cmap="viridis"):
    return mne.viz.plot_topomap(
        data, info, axes=ax, show=False, sensors=True, contours=4,
        cmap=cmap, vlim=(-vlim, vlim), outlines="head",
    )[0]


def plot_one(fname, title, cond_keys, res, fig_dir, erps, times, info):
    path = res / fname
    if not path.is_file():
        print("skip missing", path)
        return
    z = np.load(path, allow_pickle=True)
    found = largest_sig_cluster(z)
    traces = {lab: erps[k].mean(0).mean(1) * 1e6 for lab, k in cond_keys}
    colors = {lab: PALETTE[k] for lab, k in cond_keys}

    fig = plt.figure(figsize=(8.5, 4.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.45)
    ax = fig.add_subplot(gs[0, 0])
    for lab, y in traces.items():
        solid = ("cong" in lab) or ("fb+" in lab)
        ax.plot(times, y, color=colors[lab], lw=1.2, ls="-" if solid else "--", label=lab)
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
        cond = {lab: erps[k].mean(0)[t_bool].mean(0) * 1e6 for lab, k in cond_keys}
        tmap = np.asarray(z["t_obs"], dtype=float)[t_bool].mean(0)
        v_uv = max(float(np.nanmax(np.abs(v))) for v in cond.values()) or 1.0
        v_t = float(np.nanmax(np.abs(tmap))) or 1.0
        ims = []
        for ax_i, (lab, _) in zip(axes_t[:4], cond_keys):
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
    mpl.use("Agg")
    dirs = ensure_stage_dirs("feedback", "erp")
    res, fig_dir = dirs["results"], dirs["figures"]
    erps_path = res / "subject_erps.npz"
    if not erps_path.is_file():
        raise FileNotFoundError(f"Missing {erps_path}; run compute_cluster.py first")
    raw = np.load(erps_path, allow_pickle=True)
    times = np.asarray(raw["times"], dtype=float)
    ch_names = [str(c) for c in raw["ch_names"]]
    erps = fold_erps(raw)
    info = make_info(ch_names)
    for fname, title, keys in CONTRASTS:
        plot_one(fname, title, keys, res, fig_dir, erps, times, info)


if __name__ == "__main__":
    main()
