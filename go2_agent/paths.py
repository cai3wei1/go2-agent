"""
paths.py -- find the project root without hardcoding it.

Several modules need the repository root: to locate `models/`, to put the source
tree on `sys.path`, and to find `.env`. The original code did this with
`Path(__file__).resolve().parent.parent`, which silently encodes "this file is
exactly one directory below the root". Every time a file moved one level, that
expression became wrong, and the failure mode was a bare
`ModuleNotFoundError` or a missing-weights error far from the cause.

This walks upward looking for `pyproject.toml` instead, so it is correct at any
depth. `pyproject.toml` is used as the marker because it is what defines the
project; a stray `.git` or `requirements.txt` could appear in a parent by
accident, whereas the manifest is deliberate.

Nothing here imports anything else from the package, so it is safe to use from
`__init__`, from a script, or from a module that is still bootstrapping
`sys.path`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional


def project_root(start: Optional[Path] = None) -> Path:
    """The nearest ancestor containing `pyproject.toml`.

    Falls back to the ancestor containing `.git`, and finally to the parent of
    this package -- so a partially-copied tree still produces something usable
    rather than raising during import.
    """
    here = (start or Path(__file__)).resolve()
    candidates = [here.parent, *here.parents] if here.is_file() else [here, *here.parents]

    for directory in candidates:
        if (directory / "pyproject.toml").is_file():
            return directory
    for directory in candidates:
        if (directory / ".git").exists():
            return directory
    # `.../go2_agent/paths.py` -> `.../go2_agent` -> `...`
    return Path(__file__).resolve().parent.parent


def ensure_on_path(extra: Optional[Path] = None) -> Path:
    """Put the project root (and optionally another directory) on `sys.path`.

    Idempotent: inserting the same path twice would only slow imports down, and
    several entry points call this defensively.
    """
    root = project_root()
    for entry in (root, extra):
        if entry is None:
            continue
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)
    return root


__all__ = ["project_root", "ensure_on_path"]
