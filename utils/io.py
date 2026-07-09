"""Thin I/O helpers for listing and loading EEGLAB .set files."""

from __future__ import annotations

from pathlib import Path

from config.paths import GROUPS, data_dir


def list_set_files(directory: Path | str) -> list[Path]:
    """Return sorted .set paths in a directory (non-recursive)."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Data directory not found: {directory}")
    return sorted(directory.glob("*.set"))


def list_subjects(epoch: str, group: str) -> list[Path]:
    """List .set files for one epoch ('expectation'|'feedback') and group ('MDD'|'HC')."""
    group = group.upper()
    if group not in GROUPS:
        raise ValueError(f"Unknown group: {group!r}; expected one of {GROUPS}")
    return list_set_files(data_dir(epoch, group))


def load_epochs(path: Path | str, preload: bool = True):
    """Load an EEGLAB .set file as mne.Epochs (requires mne_env)."""
    import mne

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return mne.io.read_epochs_eeglab(path, verbose="ERROR")
