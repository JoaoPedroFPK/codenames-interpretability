"""Cached read access to the workbench bundle, for the UI.

The UI never touches file paths: it calls these functions. The bundle root is
``app/data`` under the repository root by default; set the environment
variable ``CODENAMES_APP_DATA`` (or call ``set_root``) to point elsewhere.
Every reader is ``functools.lru_cache``d, so repeated calls are free; call
``clear_cache()`` after a rebuild in a long-running process. Returned objects
are the parsed JSON (dicts and lists) described in ``codenames.app.schema``;
treat them as read-only, since cached values are shared between callers.

    from codenames.app import store
    store.models()                       # ['mistral', 'qwen', 'llama']
    agg = store.aggregates("mistral")
    store.board("mistral", 5350)         # None if that turn has no board file
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

from . import schema as S

_REPO_ROOT = Path(__file__).resolve().parents[2]
_root: Optional[Path] = None


def root() -> Path:
    """The bundle directory in use."""
    if _root is not None:
        return _root
    env = os.environ.get("CODENAMES_APP_DATA")
    return Path(env) if env else _REPO_ROOT / "app" / "data"


def set_root(path) -> None:
    """Point the store at another bundle directory (clears the caches)."""
    global _root
    _root = Path(path)
    clear_cache()


def _read(rel: str):
    with open(root() / rel, encoding="utf-8") as fh:
        return json.load(fh)


@functools.lru_cache(maxsize=1)
def manifest() -> Dict:
    """Build metadata: models, availability per method, sources, validation."""
    return _read(S.MANIFEST)


def models() -> List[str]:
    return list(manifest()["models"])


def model_info(model: str) -> Dict:
    """``manifest()["models"][model]``: label, layers, peaks, availability."""
    return manifest()["models"][model]


@functools.lru_cache(maxsize=8)
def aggregates(model: str) -> Dict:
    """Per-model aggregate curves (geometry, generation, lens, patching,
    rotation, attention)."""
    return _read(f"{S.AGGREGATES_DIR}/{model}.json")


@functools.lru_cache(maxsize=1)
def board_index() -> Dict:
    """All 7,703 turns: words, each model's answer and per-turn data flags."""
    return _read(S.BOARD_INDEX)


@functools.lru_cache(maxsize=1)
def _turns_by_id() -> Dict[int, Dict]:
    return {int(t["row_id"]): t for t in board_index()["turns"]}


def turn(row_id: int) -> Optional[Dict]:
    """One board-index record, or None."""
    return _turns_by_id().get(int(row_id))


def showcase(model: str) -> List[int]:
    """Row ids that have a per-board file for ``model``."""
    return list(model_info(model)["showcase_row_ids"])


@functools.lru_cache(maxsize=256)
def board(model: str, row_id: int) -> Optional[Dict]:
    """The per-board document, or None when the turn has no file for that model."""
    rel = f"{S.BOARDS_DIR}/{model}/{int(row_id)}.json"
    if not (root() / rel).exists():
        return None
    return _read(rel)


def validation() -> Dict:
    """The ledger checks run at build time (expected vs found)."""
    return manifest()["validation"]


def clear_cache() -> None:
    for fn in (manifest, aggregates, board_index, _turns_by_id, board):
        fn.cache_clear()
