"""Positive-choice proportion: Group comparison (HC vs MDD).

Subject-level p(positive) from results/behavior/behavior_clean.csv.
Stats via pingouin.ttest. Run in conda env ZJF_BBAA:

  conda activate ZJF_BBAA
  python src/behavior/compute_choice_prop.py
  python src/behavior/compute_choice_prop.py --eeg-only --drop-eeg-rejected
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
    logger = logging.getLogger("behavior.choice_prop")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(LOG_DIR / "compute_choice_prop.log", encoding="utf-8")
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
        help="Drop trials with eeg_rejected_expectation=True (usually with --eeg-only)",
    )
    return p.parse_args()


def _is_true(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(["true", "1"])


def subject_prop(df: pd.DataFrame) -> pd.DataFrame:
    """Positive-choice rate per subject."""
    g = (
        df.assign(is_pos=(df["choice"] == "positive").astype(int))
        .groupby(["subject_id", "group"], as_index=False)
        .agg(n_trials=("is_pos", "size"), n_positive=("is_pos", "sum"))
    )
    g["prop_positive"] = g["n_positive"] / g["n_trials"]
    return g


def descriptives(prop: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for grp, sub in prop.groupby("group"):
        x = sub["prop_positive"].to_numpy()
        rows.append(
            {
                "group": grp,
                "n": len(x),
                "mean_prop": float(np.mean(x)),
                "sd": float(np.std(x, ddof=1)),
                "sem": float(np.std(x, ddof=1) / np.sqrt(len(x))),
            }
        )
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def group_tests(prop: pd.DataFrame) -> pd.DataFrame:
    """Welch t-test HC vs MDD, plus one-sample vs chance (0.5) within each group."""
    hc = prop.loc[prop["group"] == "HC", "prop_positive"]
    mdd = prop.loc[prop["group"] == "MDD", "prop_positive"]
    rows = []

    between = pg.ttest(hc, mdd, correction=True)
    between.insert(0, "contrast", "HC_vs_MDD")
    rows.append(between)

    for grp, x in (("HC", hc), ("MDD", mdd)):
        one = pg.ttest(x, 0.5)
        one.insert(0, "contrast", f"{grp}_vs_chance")
        rows.append(one)

    out = pd.concat(rows, ignore_index=True)
    pcol = "p-val" if "p-val" in out.columns else "p_val"
    out["significant"] = out[pcol] < 0.05
    return out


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

    prop = subject_prop(df)
    desc = descriptives(prop)
    tests = group_tests(prop)

    prop_path = OUT_DIR / "choice_prop_subject.csv"
    desc_path = OUT_DIR / "choice_prop_descriptives.csv"
    test_path = OUT_DIR / "choice_prop_tests.csv"
    prop.to_csv(prop_path, index=False)
    desc.to_csv(desc_path, index=False)
    tests.to_csv(test_path, index=False)

    logger.info(
        "Subjects=%d (MDD=%d HC=%d)  pingouin=%s",
        prop["subject_id"].nunique(),
        (prop["group"] == "MDD").sum(),
        (prop["group"] == "HC").sum(),
        pg.__version__,
    )
    for _, r in desc.iterrows():
        logger.info(
            "%s: mean prop_positive=%.3f  SEM=%.3f  n=%d",
            r["group"],
            r["mean_prop"],
            r["sem"],
            r["n"],
        )
    pcol = "p-val" if "p-val" in tests.columns else "p_val"
    for _, r in tests.iterrows():
        star = "*" if r["significant"] else "n.s."
        logger.info(
            "%s: t=%.3f  p=%.4g  %s",
            r["contrast"],
            r["T"],
            r[pcol],
            star,
        )
    logger.info("Wrote %s | %s | %s", prop_path.name, desc_path.name, test_path.name)


if __name__ == "__main__":
    main()
