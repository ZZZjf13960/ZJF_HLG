"""Plot feedback TF cluster t-maps + topographies (Nature-style).

Congruency contrasts use cong/conf topos; FB-valence contrasts use fb± topos.

Prefer conda base. Run:
  python src/feedback/tf/plot_tfr_cluster.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.colors import Normalize
from numpy.ma import masked_where

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.paths import ensure_stage_dirs  # noqa: E402
from utils.erp import _attach_1020_positions  # noqa: E402
from utils.tf import FB_COND_MARKERS, fold_feedback_tf_power, load_subject_avg  # noqa: E402

ALPHA = 0.2
FADE = 0.22
CONG_PANELS = (
    ("MDD cong", "MDD", "cong"),
    ("MDD conf", "MDD", "conf"),
    ("HC cong", "HC", "cong"),
    ("HC conf", "HC", "conf"),
)
FB_PANELS = (
    ("MDD fb+", "MDD", "fb_pos"),
    ("MDD fb−", "MDD", "fb_neg"),
    ("HC fb+", "HC", "fb_pos"),
    ("HC fb−", "HC", "fb_neg"),
)
CONTRASTS = (
    ("cluster_MDD_cong_vs_conf.npz", "MDD cong−conf", CONG_PANELS),
    ("cluster_HC_cong_vs_conf.npz", "HC cong−conf", CONG_PANELS),
    ("cluster_congruency_main.npz", "Congruency main", CONG_PANELS),
    ("cluster_group_main_cong.npz", "Group main (cong)", CONG_PANELS),
    ("cluster_interaction_cong_minus_conf.npz", "Interaction cong", CONG_PANELS),
    ("cluster_MDD_fbpos_vs_fbneg.npz", "MDD fb+−fb−", FB_PANELS),
    ("cluster_HC_fbpos_vs_fbneg.npz", "HC fb+−fb−", FB_PANELS),
    ("cluster_fb_valence_main.npz", "FB valence main", FB_PANELS),
    ("cluster_group_main_fb.npz", "Group main (fb)", FB_PANELS),
    ("cluster_interaction_fbpos_minus_fbneg.npz", "Interaction fb", FB_PANELS),
)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
    }
)


def save_pub(fig, stem: Path, dpi: int = 300) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.png", dpi=dpi, bbox_inches="tight")


def sig_clusters(z, alpha: float = ALPHA):
    n = int(z["n_clusters"])
    pvals = np.asarray(z["pvals"], dtype=float)
    out = []
    for i in range(n):
        p = float(pvals[i])
        if p >= alpha:
            continue
        mask = np.asarray(z[f"mask_{i}"], dtype=bool)
        out.append((int(mask.sum()), i, mask, p))
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def cluster_t_and_highlight(t_obs_tf, mask):
    ch = mask.any(axis=(0, 1))
    t_map = t_obs_tf[:, :, ch].mean(axis=-1) if ch.any() else t_obs_tf.mean(axis=-1)
    n_ch = int(ch.sum()) if ch.any() else t_obs_tf.shape[-1]
    return t_map.T, mask.any(axis=2).T, n_ch


def tf_extent(times, freqs):
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    df = float(np.median(np.diff(freqs))) if len(freqs) > 1 else 0.0
    return (times[0] - dt / 2, times[-1] + dt / 2, freqs[0] - df / 2, freqs[-1] + df / 2)


def cluster_ranges(times, freqs, highlight_ft):
    ti = np.flatnonzero(highlight_ft.any(axis=0))
    fi = np.flatnonzero(highlight_ft.any(axis=1))
    return float(times[ti[0]]), float(times[ti[-1]]), float(freqs[fi[0]]), float(freqs[fi[-1]])


def make_info(ch_names):
    montage = mne.channels.make_standard_montage("standard_1020")
    std = {c.lower(): c for c in montage.ch_names}
    names = [std[c.lower()] for c in ch_names]
    info = mne.create_info(names, sfreq=100.0, ch_types="eeg")
    _attach_1020_positions(info, names)
    return info


def _draw_topo(ax, data, info, vlim, cmap="viridis"):
    return mne.viz.plot_topomap(
        data, info, axes=ax, show=False, sensors=True, contours=4,
        cmap=cmap, vlim=(-vlim, vlim), outlines="head",
    )[0]


def mean_over_tf(data_tfc, hl_tf):
    return np.asarray(data_tfc, dtype=float)[hl_tf.T].mean(axis=0)


def load_folded_tfc(avg_dir: Path) -> dict[str, np.ndarray]:
    """Grand-mean folded power as (n_t, n_f, n_ch) keyed by panel label."""
    by_g = {}
    for g in ("MDD", "HC"):
        raw = {c: load_subject_avg(avg_dir, g, c)["power"] for c in FB_COND_MARKERS}
        n = next(iter(raw.values())).shape[0]
        keep = np.ones(n, dtype=bool)
        for p in raw.values():
            keep &= ~np.isnan(p).reshape(n, -1).any(axis=1)
        raw = {c: p[keep] for c, p in raw.items()}
        by_g[g] = fold_feedback_tf_power(raw)
    out = {}
    for lab, g, key in CONG_PANELS + FB_PANELS:
        out[lab] = by_g[g][key].mean(0).transpose(2, 1, 0)
    return out


def plot_tf_panel(ax, t_ft, highlight, times, freqs, vlim, title):
    extent = tf_extent(times, freqs)
    norm = Normalize(vmin=-vlim, vmax=vlim)
    ax.imshow(
        t_ft, aspect="auto", origin="lower", extent=extent,
        cmap="viridis", norm=norm, interpolation="nearest", alpha=FADE,
    )
    if highlight is not None and highlight.any():
        ax.imshow(
            masked_where(~highlight, t_ft), aspect="auto", origin="lower",
            extent=extent, cmap="viridis", norm=norm, interpolation="nearest",
        )
        ax.contour(
            times, freqs, highlight.astype(float), levels=[0.5],
            colors="k", linewidths=0.9, origin="lower",
        )
    ax.axvline(0, color="#272727", lw=0.6)
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    return ax.images[-1] if ax.images else None


def plot_contrast(fname, title, panels, cluster_dir, fig_dir, times, freqs, conds, info):
    path = cluster_dir / fname
    if not path.is_file():
        print("skip missing", path)
        return
    z = np.load(path, allow_pickle=True)
    t_obs_tf = np.asarray(z["t_obs_tf"], dtype=float)
    found = sig_clusters(z)
    stem_base = fig_dir / fname.replace(".npz", "")

    if not found:
        t_ft = t_obs_tf.mean(axis=-1).T
        finite = np.isfinite(t_ft)
        vlim = float(np.nanmax(np.abs(t_ft[finite]))) if finite.any() else 1.0
        if not np.isfinite(vlim) or vlim == 0:
            vlim = 1.0
        fig, ax = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
        im = plot_tf_panel(ax, t_ft, None, times, freqs, vlim, f"{title} | n.s.")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Mean t", fontsize=7)
        save_pub(fig, stem_base)
        plt.close(fig)
        print("wrote", stem_base, "(n.s.)")
        return

    for rank, (size, idx, mask, p) in enumerate(found, start=1):
        t_ft, hl, n_ch = cluster_t_and_highlight(t_obs_tf, mask)
        t0, t1, f0, f1 = cluster_ranges(times, freqs, hl)
        finite = np.isfinite(t_ft)
        vlim = float(np.nanmax(np.abs(t_ft[finite]))) if finite.any() else 1.0
        if not np.isfinite(vlim) or vlim == 0:
            vlim = 1.0
        sign = "pos" if float(t_ft[hl].mean()) >= 0 else "neg"
        subtitle = (
            f"{title} {sign} c{rank} | p={p:.4f} | "
            f"{t0 * 1e3:.0f}–{t1 * 1e3:.0f} ms | {f0:.0f}–{f1:.0f} Hz | "
            f"{n_ch} ch | {size} pts"
        )
        fig = plt.figure(figsize=(8.8, 5.2))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.42)
        ax = fig.add_subplot(gs[0, 0])
        im = plot_tf_panel(ax, t_ft, hl, times, freqs, vlim, subtitle)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cbar.set_label("Mean t", fontsize=7)

        gs_t = gs[1, 0].subgridspec(1, 5, wspace=0.35)
        axes_t = [fig.add_subplot(gs_t[0, i]) for i in range(5)]
        cond_topos = {lab: mean_over_tf(conds[lab], hl) for lab, _, _ in panels}
        tmap = mean_over_tf(t_obs_tf, hl)
        v_pow = max(float(np.nanmax(np.abs(v))) for v in cond_topos.values()) or 1.0
        v_t = float(np.nanmax(np.abs(tmap))) or 1.0
        ims = []
        for ax_i, (lab, _, _) in zip(axes_t[:4], panels):
            ims.append(_draw_topo(ax_i, cond_topos[lab], info, v_pow))
            ax_i.set_title(lab, fontsize=7)
        im_t = _draw_topo(axes_t[4], tmap, info, v_t)
        axes_t[4].set_title("t-map", fontsize=7)
        c1 = fig.colorbar(ims[0], ax=axes_t[:4], fraction=0.04, pad=0.02)
        c1.set_label("power", fontsize=6)
        c2 = fig.colorbar(im_t, ax=axes_t[4], fraction=0.08, pad=0.04)
        c2.set_label("t", fontsize=6)

        stem = stem_base if len(found) == 1 else Path(f"{stem_base}_c{rank}")
        save_pub(fig, stem)
        plt.close(fig)
        print("wrote", stem)


def main() -> None:
    mpl.use("Agg")
    dirs = ensure_stage_dirs("feedback", "tf")
    cluster_dir = dirs["results"] / "cluster"
    avg_dir = dirs["results"] / "subject_avg"
    fig_dir = dirs["figures"] / "cluster"
    meta_path = cluster_dir / "meta.npz"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}; run compute_tfr_cluster.py first")
    meta = np.load(meta_path, allow_pickle=True)
    times = np.asarray(meta["times"], dtype=float)
    freqs = np.asarray(meta["freqs"], dtype=float)
    ch_names = [str(c) for c in meta["ch_names"]]
    info = make_info(ch_names)
    conds = load_folded_tfc(avg_dir)
    for fname, title, panels in CONTRASTS:
        plot_contrast(fname, title, panels, cluster_dir, fig_dir, times, freqs, conds, info)


if __name__ == "__main__":
    main()
