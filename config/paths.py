"""Project paths, markers, and stage-directory helpers."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Raw EEG data (read-only; do not modify these directories)
# ---------------------------------------------------------------------------
DATA_EXPECTATION = {
    "MDD": Path(r"F:\HLG\HLG_mdd\EEG_social\6ica_re"),
    "HC": Path(r"F:\HLG\HLG_hc\EEG_social\6ica_re"),
}
DATA_FEEDBACK = {
    "MDD": Path(r"F:\HLG\HLG_mdd\EEG_social\5fb_ica_re"),
    "HC": Path(r"F:\HLG\HLG_hc\EEG_social\5fb_ica_re"),
}

# Behavioral data (read-only E-Prime export; do not modify)
BEHAVIOR_RAW = Path(r"F:\HLG\social_cue_valid3(1).xlsx")

# EEG bad-epoch CSVs (1-based index into continuous kept-trial order)
EEG_REMOVE = {
    "expectation": {
        "MDD": Path(r"F:\HLG\HLG_mdd\EEG_social\4remove"),
        "HC": Path(r"F:\HLG\HLG_hc\EEG_social\4remove"),
    },
    "feedback": {
        "MDD": Path(r"F:\HLG\HLG_mdd\EEG_social\5fb_remove"),
        "HC": Path(r"F:\HLG\HLG_hc\EEG_social\5fb_remove"),
    },
}

# ---------------------------------------------------------------------------
# Project output roots
# ---------------------------------------------------------------------------
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
LOGS = ROOT / "logs"
SRC = ROOT / "src"
TESTS = ROOT / "tests"

EPOCHS = ("expectation", "feedback")
GROUPS = ("MDD", "HC")

# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------
# Expectation: response to anticipated evaluation after seeing other's name
MARK_EXP_POS = 18  # positive expectation
MARK_EXP_NEG = 19  # negative expectation

# Feedback: expectation × actual feedback
MARK_FB_CONGRUENT_POS = 188  # expect pos, feedback pos
MARK_FB_CONFLICT_NEG = 189  # expect pos, feedback neg
MARK_FB_CONFLICT_POS = 198  # expect neg, feedback pos
MARK_FB_CONGRUENT_NEG = 199  # expect neg, feedback neg

MARKER_LABELS = {
    MARK_EXP_POS: "expectation_positive",
    MARK_EXP_NEG: "expectation_negative",
    MARK_FB_CONGRUENT_POS: "congruent_positive",
    MARK_FB_CONFLICT_NEG: "conflict_negative",
    MARK_FB_CONFLICT_POS: "conflict_positive",
    MARK_FB_CONGRUENT_NEG: "congruent_negative",
}

EXPECTATION_MARKERS = (MARK_EXP_POS, MARK_EXP_NEG)
FEEDBACK_MARKERS = (
    MARK_FB_CONGRUENT_POS,
    MARK_FB_CONFLICT_NEG,
    MARK_FB_CONFLICT_POS,
    MARK_FB_CONGRUENT_NEG,
)


def data_dir(epoch: str, group: str) -> Path:
    """Return raw data directory for an epoch ('expectation'|'feedback') and group."""
    epoch = epoch.lower()
    group = group.upper()
    if group not in GROUPS:
        raise ValueError(f"Unknown group: {group!r}; expected one of {GROUPS}")
    if epoch == "expectation":
        return DATA_EXPECTATION[group]
    if epoch == "feedback":
        return DATA_FEEDBACK[group]
    raise ValueError(f"Unknown epoch: {epoch!r}; expected one of {EPOCHS}")


def stage_dirs(epoch: str, stage: str) -> dict[str, Path]:
    """Return src/results/figures/logs/tests paths for an analysis stage."""
    epoch = epoch.lower()
    if epoch not in EPOCHS:
        raise ValueError(f"Unknown epoch: {epoch!r}; expected one of {EPOCHS}")
    stage = stage.lower().strip().replace(" ", "_")
    return {
        "src": SRC / epoch / stage,
        "results": RESULTS / epoch / stage,
        "figures": FIGURES / epoch / stage,
        "logs": LOGS / epoch / stage,
        "tests": TESTS / epoch,
    }


def ensure_stage_dirs(epoch: str, stage: str) -> dict[str, Path]:
    """Create stage subdirs under src/results/figures/logs (and ensure tests/epoch)."""
    dirs = stage_dirs(epoch, stage)
    for key in ("src", "results", "figures", "logs", "tests"):
        dirs[key].mkdir(parents=True, exist_ok=True)
    return dirs
