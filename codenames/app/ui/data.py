"""The workbench's only door to data.

Every page and callback reads through the four functions below, which return
the *view model* documented here. The source is the real bundle
(``codenames.app.store`` reading ``app/data/``, mapped by ``real``) when a
bundle is present, otherwise the synthetic ``mock`` module. Set ``CN_APP_SOURCE=mock`` to
force the mock (the UI tests do). Switching sources is this file only.

View model
----------
``manifest()``::

    {source: "store"|"mock", n_turns, samples: {...},
     models: [{key, label, short, n_layers, peaks: [p1, p2], trough,
               methods: {geometry, vectors, lens, patching, rotation, cumulative,
                         persistence, attention}: bool, pending: [str]}]}

``aggregates(model)`` (fractions are 0-1, rotation effects are percent)::

    {layers: [0..L],
     geometry: {top1, lo, hi, margin (standardised)|None, random_init|None},
     generation: {accuracy, parseable, human},
     lens: {raw: {top1, lo, hi}, tuned: {...}, random_init, shuffle_p975, emergence: {raw, tuned}} | None,
     patching: {denoise: {role: {mean, lo, hi}}, noise: {...}, null: {denoise, noise}, n,
                perm_threshold: {denoise, noise}} | None,
     attention: {to_hint: [...], to_cand_target: [...], to_cand_other: [...]} | None,
     rotation: {sweep: {arm: {mean, lo, hi}}, dose: {"<layer>": {alpha, mean, lo, hi}},
                cumulative: {start, valid_control, arms: {arm: {mean, lo, hi}}, single: {arm: [...]}} | None,
                persistence: {"<start>": {offsets, layers, share}} | None, n,
                overwrite: {layers, cand_all} | None} | None}

``board_index()``: list of ``{row_id, hint, targets, candidates, n_candidates,
models: {model: {answer|None, correct|None, has: {board, geometry, vectors, lens,
patching, rotation, attention}}}}``; ``has.board`` means ``board()`` returns a
document (the real bundle stores one only for showcase turns).

``board(model, row_id)``::

    {row_id, model, hint, targets, candidates, answer, correct, n_layers,
     donor: {row_id, hint, target} | None,
     cosine: [[cos per candidate] per layer],
     projection: {points: [[[x, y] for hint, *candidates] per layer] (degrees; hint at 0, 0;
                 radius = exact angle to the hint), method, unit, explained: [share per layer]} | None,
     lens: {raw: [[logit per candidate] per layer], tuned: ...} | None,
     patching: {ld_clean, ld_corrupt, roles, denoise: {role: [e per layer]}, noise: {...}} | None,
     rotation: {ld_clean, ld_corrupt, cos_target_before, cos_donor_before, cos_pool_mean,
                arms: {arm: {ld: [...], cos_target_after, cos_donor_after}},
                dose: {"<layer>": {alpha, ld}} | None,
                cumulative: {start, valid_control, arms: {arm: [ld per start]}} | None,
                persistence: {"<start>": {offsets, layers, spread, spread_clean}} | None} | None,
     attention: {to_hint: [...], ...} | None,
     prompt: {clean: [{t, role}], corrupt: [...]} | None}
"""

from __future__ import annotations

import functools
import os
from typing import List, Optional

from . import mock

_SOURCE = None


def _real():
    """The real-bundle adapter if a bundle is present, else None."""
    if os.environ.get("CN_APP_SOURCE", "").lower() == "mock":
        return None
    try:
        from codenames.app import store
        store.manifest()
    except (ImportError, OSError, ValueError, KeyError):
        return None
    from . import real
    return real


def source():
    global _SOURCE
    if _SOURCE is None:
        r = _real()
        _SOURCE = ("store", r) if r is not None else ("mock", mock)
    return _SOURCE


def reset():
    """Forget the chosen source and every cache (tests, and after a rebuild)."""
    global _SOURCE
    _SOURCE = None
    try:
        from codenames.app import store
        store.clear_cache()
        from . import real
        for f in (real.manifest, real.aggregates, real.board_index):
            f.cache_clear()
    except ImportError:
        pass
    for f in (manifest, aggregates, board_index, _board_cached, _index_by_id):
        f.cache_clear()


def is_mock() -> bool:
    return source()[0] == "mock"


@functools.lru_cache(maxsize=1)
def manifest() -> dict:
    kind, mod = source()
    m = mod.manifest()
    m = dict(m)
    m["source"] = kind
    return m


def model_keys() -> List[str]:
    return [m["key"] for m in manifest()["models"]]


def model_info(model: str) -> dict:
    for m in manifest()["models"]:
        if m["key"] == model:
            return m
    raise KeyError(model)


@functools.lru_cache(maxsize=8)
def aggregates(model: str) -> dict:
    return source()[1].aggregates(model)


@functools.lru_cache(maxsize=1)
def board_index() -> List[dict]:
    return list(source()[1].board_index())


@functools.lru_cache(maxsize=1)
def _index_by_id() -> dict:
    return {int(b["row_id"]): b for b in board_index()}


def index_row(row_id: int) -> Optional[dict]:
    return _index_by_id().get(int(row_id))


@functools.lru_cache(maxsize=256)
def _board_cached(model: str, row_id: int) -> dict:
    return source()[1].board(model, int(row_id))


def board(model: str, row_id: int) -> Optional[dict]:
    try:
        return _board_cached(model, int(row_id))
    except KeyError:
        return None
