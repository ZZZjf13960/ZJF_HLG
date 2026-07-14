"""Three-way mixed ANOVA on unpleasantness: Group × Choice × Congruency (2×2×2).

Only rated trials. Within factors:
  choice     — positive / negative expectation
  congruent  — congruent / incongruent (choice == other_resp)

Subjects must have ratings in all four choice × congruency cells.
Full mixed factorial uses statsmodels (subject fixed effects); pingouin
mixed_anova supports only one within factor. Run in conda env ZJF_BBAA:

  conda activate ZJF_BBAA
  python src/behavior/compute_unpleasant_anova.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.paths import LOGS, RESULTS  # noqa: E402

BEH_CSV = RESULTS / "behavior" / "behavior_clean.csv"
OUT_DIR = RESULTS / "behavior"
LOG_DIR = LOGS / "behavior"
WITHIN_CELLS = (
    ("negative", "congruent"),
    ("negative", "incongruent"),
    ("positive", "congruent"),
    ("positive", "incongruent"),
)
EFFECT_LABELS = {
    "group": "group",
    "choice": "choice",
    "congruent": "congruent",
    "group:choice": "group_x_choice",
    "group:congruent": "group_x_congruent",
    "choice:congruent": "choice_x_congruent",
    "group:choice:congruent": "group_x_choice_x_congruent",
}


def _setup_log() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("behavior.unpleasant_anova")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(LOG_DIR / "compute_unpleasant_anova.log", encoding="utf-8")
    sh = logging.StreamHandler()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (fh, sh):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--eeg-only",
        action="store_true",
        help="Keep only subjects with feedback EEG (in_eeg_feedback)",
    )
    p.add_argument(
        "--drop-eeg-rejected",
        action="store_true",
        help=(
            "Drop trials with eeg_rejected_feedback=True "
            "(align with kept feedback EEG epochs; usually with --eeg-only)"
        ),
    )
    return p.parse_args()


def _is_true(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(["true", "1"])


def add_factors(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["congruent"] = np.where(
        out["choice"] == out["other_resp"], "congruent", "incongruent"
    )
    return out


def subject_means(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    g = (
        df.groupby(["subject_id", "group", "choice", "congruent"], as_index=False)[
            "unpleasantness"
        ]
        .mean()
        .rename(columns={"unpleasantness": "unpleasant_mean"})
    )
    n_cells = g.groupby("subject_id").size()
    keep = n_cells[n_cells == len(WITHIN_CELLS)].index
    dropped = sorted(set(g["subject_id"]) - set(keep))
    return g[g["subject_id"].isin(keep)].reset_index(drop=True), dropped


def _effect_key(term: str) -> str | None:
    """Map statsmodels anova term to short effect key."""
    if "subject_id" in term or term == "Residual" or term == "Intercept":
        return None
    parts = []
    for fac in ("group", "choice", "congruent"):
        if f"C({fac})" in term:
            parts.append(fac)
    if not parts:
        return None
    return ":".join(parts)


def mixed_anova_3way(means: pd.DataFrame) -> pd.DataFrame:
    """Group (between) × choice × congruent via OLS with subject fixed effects."""
    model = ols(
        "unpleasant_mean ~ C(group) * C(choice) * C(congruent) + C(subject_id)",
        data=means,
    ).fit()
    table = anova_lm(model, typ=3)
    resid_ss = float(table.loc["Residual", "sum_sq"])
    resid_df = float(table.loc["Residual", "df"])

    rows = []
    for term, row in table.iterrows():
        key = _effect_key(str(term))
        if key is None:
            continue
        ss = float(row["sum_sq"])
        df_num = int(row["df"])
        ms = ss / df_num
        ms_err = resid_ss / resid_df
        f_val = ms / ms_err
        rows.append(
            {
                "effect": EFFECT_LABELS.get(key, key),
                "F": f_val,
                "df_num": df_num,
                "df_den": resid_df,
                "p": float(row["PR(>F)"]),
                "np2": ss / (ss + resid_ss),
                "significant": float(row["PR(>F)"]) < 0.05,
            }
        )
    order = list(EFFECT_LABELS.values())
    out = pd.DataFrame(rows)
    out["_ord"] = out["effect"].map({e: i for i, e in enumerate(order)})
    return out.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)


def descriptives(means: pd.DataFrame) -> pd.DataFrame:
    rows = []
    choice_ord = {"negative": 0, "positive": 1}
    cong_ord = {"congruent": 0, "incongruent": 1}
    for (grp, ch, cong), sub in means.groupby(["group", "choice", "congruent"]):
        x = sub["unpleasant_mean"].to_numpy()
        rows.append(
            {
                "group": grp,
                "choice": ch,
                "congruent": cong,
                "n": len(x),
                "mean_unpleasant": float(np.mean(x)),
                "sd": float(np.std(x, ddof=1)),
                "sem": float(np.std(x, ddof=1) / np.sqrt(len(x))),
            }
        )
    return (
        pd.DataFrame(rows)
        .assign(
            _oc=lambda d: d["choice"].map(choice_ord),
            _og=lambda d: d["congruent"].map(cong_ord),
        )
        .sort_values(["group", "_oc", "_og"])
        .drop(columns=["_oc", "_og"])
        .reset_index(drop=True)
    )


def main() -> None:
    args = _parse_args()
    logger = _setup_log()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not BEH_CSV.is_file():
        raise FileNotFoundError(f"Run compute_clean.py first: {BEH_CSV}")

    df = pd.read_csv(BEH_CSV, na_values=["NA"])
    n0 = len(df)
    df = df.dropna(subset=["unpleasantness"])
    logger.info("Rated trials only  (%d → %d trials)", n0, len(df))

    if args.eeg_only:
        n1 = len(df)
        df = df[_is_true(df["in_eeg_feedback"])]
        logger.info("Filter: in_eeg_feedback only  (%d → %d trials)", n1, len(df))
    if args.drop_eeg_rejected:
        n2 = len(df)
        rejected = _is_true(df["eeg_rejected_feedback"])
        df = df[~rejected]
        logger.info(
            "Filter: drop eeg_rejected_feedback  (%d → %d trials, dropped %d)",
            n2,
            len(df),
            int(rejected.sum()),
        )

    df = add_factors(df)
    means, dropped = subject_means(df)
    if dropped:
        logger.info(
            "Dropped %d subjects missing ≥1 cell: %s",
            len(dropped),
            ", ".join(dropped),
        )

    anova = mixed_anova_3way(means)
    desc = descriptives(means)

    means_path = OUT_DIR / "unpleasant_subject_means.csv"
    anova_path = OUT_DIR / "unpleasant_anova.csv"
    desc_path = OUT_DIR / "unpleasant_descriptives.csv"
    means.to_csv(means_path, index=False)
    anova.to_csv(anova_path, index=False)
    desc.to_csv(desc_path, index=False)

    logger.info(
        "Subjects=%d (MDD=%d HC=%d)  design=Group×Choice×Congruency",
        means["subject_id"].nunique(),
        means.loc[means.group == "MDD", "subject_id"].nunique(),
        means.loc[means.group == "HC", "subject_id"].nunique(),
    )
    for _, r in anova.iterrows():
        star = "*" if r["significant"] else "n.s."
        logger.info(
            "%s: F(%.0f, %.0f)=%.3f  p=%.4g  np2=%.3f  %s",
            r["effect"],
            r["df_num"],
            r["df_den"],
            r["F"],
            r["p"],
            r["np2"],
            star,
        )
    logger.info("Wrote %s | %s | %s", means_path.name, anova_path.name, desc_path.name)


if __name__ == "__main__":
    main()
