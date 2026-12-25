"""Where the data lives.

``data/`` (the saved GOV.UK pages in ``data/docs`` and ``data/known_gaps.json``) is found like this:
  1. the folder named in the environment variable RIGHTSWISE_DATA, if it is set;
  2. otherwise ``data/`` at the repository root (works for a clone and for ``pip install -e``).
A normal (non-editable) install has no repository root, so set RIGHTSWISE_DATA there.
"""
from __future__ import annotations

import os
from pathlib import Path


def data_dir() -> Path:
    return Path(os.environ.get("RIGHTSWISE_DATA") or Path(__file__).resolve().parents[2] / "data")
