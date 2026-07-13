"""Two-way mixed ANOVA on behavioral RT: Group (between) × Choice (within).

Uses subject-level mean RT from results/behavior/behavior_clean.csv.
Stats via pingouin.mixed_anova. Run in conda env ZJF_BBAA:

  conda activate ZJF_BBAA
  python src/behavior/compute_rt_anova.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.paths import LOGS, RESULTS  # noqa: E402

BEH_CSV = RESULTS / "behavior" / "behavior_clean.csv"
OUT_DIR = RESULTS / "behavior"
LOG_DIR = LOGS / "behavior"


def _setup_log() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("behavior.rt_anova")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(LOG_DIR / "compute_rt_anova.log", encoding="utf-8")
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
        help="Keep only subjects with expectation EEG (in_eeg_expectation)",
    )
    p.add_argument(
        "--drop-eeg-rejected",
        action="store_true",
        help=(
            "Drop trials with eeg_rejected_expectation=True "
            "(align RT with kept expectation EEG epochs; usually with --eeg-only)"
        ),
    )
    return p.parse_args()


def _is_true(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(["true", "1"])


def subject_means(df: pd.DataFrame) -> pd.DataFrame:
    """Mean RT per subject × choice (positive / negative)."""
    g = (
        df.groupby(["subject_id", "group", "choice"], as_index=False)["rt_ms"]
        .mean()
        .rename(columns={"rt_ms": "rt_mean"})
    )
    counts = g.groupby("subject_id")["choice"].nunique()
    keep = counts[counts == 2].index
    return g[g["subject_id"].isin(keep)].reset_index(drop=True)


def descriptives(means: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (grp, ch), sub in means.groupby(["group", "choice"]):
        x = sub["rt_mean"].to_numpy()
        rows.append(
            {
                "group": grp,
                "choice": ch,
                "n": len(x),
                "mean_rt_ms": float(np.mean(x)),
                "sd": float(np.std(x, ddof=1)),
                "sem": float(np.std(x, ddof=1) / np.sqrt(len(x))),
            }
        )
    return pd.DataFrame(rows).sort_values(["group", "choice"]).reset_index(drop=True)


def mixed_anova(means: pd.DataFrame) -> pd.DataFrame:
    """Group (between) × choice (within) mixed ANOVA via pingouin."""
    anova = pg.mixed_anova(
        data=means,
        dv="rt_mean",
        between="group",
        within="choice",
        subject="subject_id",
        correction=True,
    )
    anova["significant"] = anova["p_unc"] < 0.05
    return anova


def main() -> None:
    args = _parse_args()
    logger = _setup_log()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not BEH_CSV.is_file():
        raise FileNotFoundError(f"Run compute_clean.py first: {BEH_CSV}")

    df = pd.read_csv(BEH_CSV, na_values=["NA"])
    n0 = len(df)
    if args.eeg_only:
        df = df[_is_true(df["in_eeg_expectation"])]
        logger.info("Filter: in_eeg_expectation only  (%d → %d trials)", n0, len(df))
    if args.drop_eeg_rejected:
        n1 = len(df)
        rejected = _is_true(df["eeg_rejected_expectation"])
        df = df[~rejected]
        logger.info(
            "Filter: drop eeg_rejected_expectation  (%d → %d trials, dropped %d)",
            n1,
            len(df),
            int(rejected.sum()),
        )

    means = subject_means(df)
    anova = mixed_anova(means)
    desc = descriptives(means)

    means_path = OUT_DIR / "rt_subject_means.csv"
    anova_path = OUT_DIR / "rt_anova.csv"
    desc_path = OUT_DIR / "rt_descriptives.csv"
    means.to_csv(means_path, index=False)
    anova.to_csv(anova_path, index=False)
    desc.to_csv(desc_path, index=False)

    n_subj = means["subject_id"].nunique()
    logger.info(
        "Subjects=%d (MDD=%d HC=%d)  pingouin=%s",
        n_subj,
        means.loc[means.group == "MDD", "subject_id"].nunique(),
        means.loc[means.group == "HC", "subject_id"].nunique(),
        pg.__version__,
    )
    for _, r in anova.iterrows():
        star = "*" if r["significant"] else "n.s."
        logger.info(
            "%s: F(%.0f, %.1f)=%.3f  p=%.4g  np2=%.3f  %s",
            r["Source"],
            r["DF1"],
            r["DF2"],
            r["F"],
            r["p_unc"],
            r["np2"],
            star,
        )
    logger.info("Wrote %s | %s | %s", means_path.name, anova_path.name, desc_path.name)


if __name__ == "__main__":
    main()
