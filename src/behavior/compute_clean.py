"""Clean behavioral data from E-Prime export into a tidy trial-level table.

Source: social_cue_valid3(1).xlsx (already trial-culled; SubTrial resets per block).
trial_number is continuous 1..N per subject (Block, SubTrial order) so it aligns
with bad_epoch_index in EEG 4remove / 5fb_remove CSVs.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.paths import BEHAVIOR_RAW, EEG_REMOVE, LOGS, RESULTS  # noqa: E402
from utils.io import list_subjects  # noqa: E402

# asdfghjkl;' → 0–10 (E-Prime may wrap ; and ' as {;} / {'})
RATING_KEYS = {
    "a": 0,
    "s": 1,
    "d": 2,
    "f": 3,
    "g": 4,
    "h": 5,
    "j": 6,
    "k": 7,
    "l": 8,
    ";": 9,
    "{;}": 9,
    "'": 10,
    "{'}": 10,
}

OUT_DIR = RESULTS / "behavior"
LOG_DIR = LOGS / "behavior"
OUT_CSV = OUT_DIR / "behavior_clean.csv"


def _setup_log() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("behavior.compute_clean")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(LOG_DIR / "compute_clean.log", encoding="utf-8")
    sh = logging.StreamHandler()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (fh, sh):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def _subject_id(group: str, num: int) -> str:
    return f"{group}{num:03d}"


def _eeg_ids(epoch: str) -> set[str]:
    ids: set[str] = set()
    for group in ("MDD", "HC"):
        for p in list_subjects(epoch, group):
            ids.add(p.stem)
    return ids


def _map_rating(val) -> float | None:
    if pd.isna(val):
        return None
    key = str(val).strip()
    if key not in RATING_KEYS:
        raise ValueError(f"Unknown pleasantness key: {val!r}")
    return RATING_KEYS[key]


def _load_bad_epochs(epoch: str) -> dict[str, set[int]]:
    """subject_id → set of 1-based bad_epoch_index from remove CSVs."""
    out: dict[str, set[int]] = {}
    for group, folder in EEG_REMOVE[epoch].items():
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in folder.glob("*_removed_bad_epochs.csv"):
            sid = path.name.split("_")[0]
            df = pd.read_csv(path)
            if df.empty or "bad_epoch_index" not in df.columns:
                out[sid] = set()
            else:
                out[sid] = set(df["bad_epoch_index"].astype(int))
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["subject_id"] = [
        _subject_id(g, int(n)) for g, n in zip(work["Group"], work["Subject"])
    ]
    work = work.sort_values(
        ["Group", "Subject", "Block", "SubTrial"], kind="mergesort"
    ).reset_index(drop=True)
    work["trial_number"] = work.groupby("subject_id", sort=False).cumcount() + 1

    out = pd.DataFrame(
        {
            "subject_id": work["subject_id"],
            "group": work["Group"].astype(str),
            "subject_num": work["Subject"].astype(int),
            "block": work["Block"].astype(int),
            "trial_in_block": work["SubTrial"].astype(int),
            "trial_number": work["trial_number"].astype(int),
            "choice": work["face1.RESP"].astype(str),
            "rt_ms": work["face1.RT"].astype(int),
            "other_resp": work["other_resp"].astype(str),
            "gender": work["gender"].astype(int),
            "unpleasantness": [_map_rating(v) for v in work["pleasantness1.RESP"]],
        }
    )

    eeg_exp = _eeg_ids("expectation")
    eeg_fb = _eeg_ids("feedback")
    out["in_eeg_expectation"] = out["subject_id"].isin(eeg_exp)
    out["in_eeg_feedback"] = out["subject_id"].isin(eeg_fb)

    bad_exp = _load_bad_epochs("expectation")
    bad_fb = _load_bad_epochs("feedback")
    rej_exp = [
        (tn in bad_exp.get(sid, set())) if sid in eeg_exp else pd.NA
        for sid, tn in zip(out["subject_id"], out["trial_number"])
    ]
    rej_fb = [
        (tn in bad_fb.get(sid, set())) if sid in eeg_fb else pd.NA
        for sid, tn in zip(out["subject_id"], out["trial_number"])
    ]
    out["eeg_rejected_expectation"] = pd.Series(rej_exp, dtype="boolean")
    out["eeg_rejected_feedback"] = pd.Series(rej_fb, dtype="boolean")
    return out


def main() -> None:
    logger = _setup_log()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not BEHAVIOR_RAW.is_file():
        raise FileNotFoundError(BEHAVIOR_RAW)

    logger.info("Reading %s", BEHAVIOR_RAW)
    raw = pd.read_excel(BEHAVIOR_RAW, sheet_name="Sheet1")
    logger.info(
        "Raw rows=%d subjects=%d",
        len(raw),
        raw.groupby(["Group", "Subject"]).ngroups,
    )

    tidy = clean(raw)
    n_rej_exp = int(tidy["eeg_rejected_expectation"].fillna(False).astype(bool).sum())
    n_rej_fb = int(tidy["eeg_rejected_feedback"].fillna(False).astype(bool).sum())
    unknown = tidy.loc[
        ~tidy["in_eeg_expectation"] & ~tidy["in_eeg_feedback"], "subject_id"
    ].unique()
    tidy.to_csv(OUT_CSV, index=False, na_rep="NA")
    logger.info(
        "Wrote %s rows=%d subjects=%d trial_number=1..N/subject "
        "eeg_rej_exp=%d eeg_rej_fb=%d",
        OUT_CSV,
        len(tidy),
        tidy["subject_id"].nunique(),
        n_rej_exp,
        n_rej_fb,
    )
    if len(unknown):
        logger.info("Behavior-only (no EEG): %s", ", ".join(sorted(unknown)))


if __name__ == "__main__":
    main()
