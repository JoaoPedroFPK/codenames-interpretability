"""Loading the tables written by the equalising stage.

Runs made before commit 499b3a3 forced the corrupted run with the clean
answer text. Where that text quotes the hint (Mistral), the corrupted-run
logit difference, and so the denominator of every "share of the logit
difference removed", was computed on a text the corrupted prompt does not
match. A later run of the same turns with the replacement hint substituted
(``<model>_causal_equalise_baseline_cum_<condition>.parquet``) holds the
corrected value per turn. ``read_equalise`` swaps it in, keeps the value as
run in ``ld_corrupt_as_run`` and drops the turns the corrected run excludes
(clean and corrupted texts of different length). Files of a model without
such a run are returned unchanged.
"""
from __future__ import annotations

import os
import re
from typing import Optional, Sequence

import numpy as np
import pandas as pd

_NAME = re.compile(r"^(?P<prefix>.+)_causal_equalise_.*?(?P<cond>(?:no|with)_social)(?:_split)?\.parquet$")
_cache: dict = {}


def _corrected(path: str) -> Optional[pd.DataFrame]:
    m = _NAME.match(os.path.basename(path))
    if m is None:
        return None
    fix = os.path.join(os.path.dirname(path),
                       f"{m['prefix']}_causal_equalise_baseline_cum_{m['cond']}.parquet")
    if os.path.abspath(fix) == os.path.abspath(path) or not os.path.exists(fix):
        return None
    if fix not in _cache:
        b = pd.read_parquet(fix, columns=["row_id", "ld_clean", "ld_corrupt"])
        _cache[fix] = b.drop_duplicates("row_id").set_index("row_id")
    return _cache[fix]


def read_equalise(path: str, columns: Optional[Sequence[str]] = None, *,
                  drop: bool = True) -> pd.DataFrame:
    """``drop=False`` keeps the turns the corrected run excludes, with a
    missing ``ld_corrupt``, for readouts that do not use the denominator."""
    df = pd.read_parquet(path, columns=None if columns is None else list(columns))
    fix = _corrected(path)
    if fix is None or "ld_corrupt" not in df.columns:
        return df
    key = df if {"row_id", "ld_clean"} <= set(df.columns) else pd.read_parquet(
        path, columns=["row_id", "ld_clean"])
    first = key.drop_duplicates("row_id").set_index("row_id")["ld_clean"]
    shared = first.index.intersection(fix.index)
    # A run on other turns, or on another prompt (a different clean logit
    # difference), has no corrected value here: leave it as run.
    if len(shared) == 0 or float(np.abs(first.loc[shared] - fix.loc[shared, "ld_clean"]).max()) > 1.0:
        print(f"[equalise_io] {os.path.basename(path)}: no corrected denominator for this run; left as run")
        return df
    keep = key["row_id"].isin(fix.index).to_numpy() if drop else np.ones(len(df), bool)
    df = df.loc[keep].copy()
    df["ld_corrupt_as_run"] = df["ld_corrupt"]
    df["ld_corrupt"] = key.loc[keep, "row_id"].map(fix["ld_corrupt"]).to_numpy()
    return df
