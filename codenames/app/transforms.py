"""Pure transforms behind the workbench bundle (no file I/O, no big data).

Everything here is a small function of arrays or frames so it can be tested
on synthetic fixtures (``tests/app``). Where a quantity has a definition in the
research code, these functions CALL that code (readout rule, role basis, grid
roles, effect formula) instead of restating it; the only new computations are
the 2-D projection, the vectorised lens scorer (checked against
``lens.apply.compute_scores``), and summaries (means, rounding).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..causal.basis import (
    ROLES,
    end_of_list_positions,
    role_of_each_token,
    role_positions,
    span_positions,
)
from ..causal.grid import grid_role_positions
from ..causal.positions import answer_position, is_word_first, readout_index
from ..lens.apply import Readout, rmsnorm_np
from ..lens.readout import build_token_table
from ..lens.tuned import TunedLens

# ---------------------------------------------------------------------------
# JSON-safe rounding
# ---------------------------------------------------------------------------


def rnd(x, nd: int = 4):
    """Round a scalar for JSON; NaN/inf -> None, numpy scalars -> Python."""
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    try:
        v = float(x)
    except (TypeError, ValueError):
        return x
    if not math.isfinite(v):
        return None
    r = round(v, nd)
    return 0.0 if r == 0 else r


def rnd_list(values: Iterable, nd: int = 4) -> list:
    """Round a 1-D or nested sequence (arrays included) element-wise."""
    arr = values.tolist() if isinstance(values, np.ndarray) else values
    out = []
    for v in arr:
        if isinstance(v, (list, tuple, np.ndarray)):
            out.append(rnd_list(v, nd))
        else:
            out.append(rnd(v, nd))
    return out


def jsonable(obj, nd: int = 6):
    """Recursively convert numpy / pandas values into JSON-safe Python."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v, nd) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist(), nd)
    if isinstance(obj, (str,)) or obj is None:
        return obj
    if isinstance(obj, (bool, np.bool_, int, np.integer, float, np.floating)):
        return rnd(obj, nd)
    return obj


# ---------------------------------------------------------------------------
# 2-D projection of hint + candidates
# ---------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 0)


def _procrustes_2d(moving: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Orthogonal 2x2 R (rotation or reflection) minimising ||moving R - ref||."""
    m = moving.T @ reference
    u, _, vt = np.linalg.svd(m)
    return u @ vt


def hint_polar_projection(
    hint: np.ndarray, cands: np.ndarray, cos: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Hint-centred azimuthal-equidistant projection, aligned across layers.

    ``hint`` is ``[L, d]`` and ``cands`` ``[L, n, d]`` (raw pooled vectors).
    At every layer the hint sits at the origin and candidate ``i`` sits at
    distance ``theta_i = arccos(cos(hint, cand_i))`` (degrees) from it, so the
    one relation the paper measures, each candidate's cosine to the hint, is
    preserved EXACTLY (nearest candidate = smallest radius). The direction of
    each point is the candidate's component orthogonal to the hint, projected
    on the top-2 principal axes of those (unit) orthogonal components; that
    axis pair is arbitrary up to rotation/reflection, so each layer's frame is
    orthogonal-Procrustes aligned to the previous layer's, which removes
    frame flips and spins and makes the layer sequence animate smoothly.

    ``cos`` (``[L, n]``) overrides the cosines computed from the vectors, so
    radii can be taken from the metrics table the geometry panel shows.

    Returns ``xy`` ``[L, n, 2]`` (degrees), ``theta`` ``[L, n]`` (degrees),
    ``explained`` ``[L]`` (share of the orthogonal components' energy on the
    two axes: how faithful the azimuths are), ``cos`` ``[L, n]`` used.
    """
    hint = np.asarray(hint, dtype=np.float64)
    cands = np.asarray(cands, dtype=np.float64)
    n_layers, n, _ = cands.shape
    h = _unit(hint)
    u = _unit(cands)
    c_vec = np.einsum("lnd,ld->ln", u, h)
    c = c_vec if cos is None else np.asarray(cos, dtype=np.float64)
    theta = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
    xy = np.zeros((n_layers, n, 2))
    explained = np.zeros(n_layers)
    prev = None
    for layer in range(n_layers):
        w = u[layer] - c_vec[layer][:, None] * h[layer][None, :]
        w = _unit(w)
        if n >= 2 and np.any(w):
            _, s, vt = np.linalg.svd(w, full_matrices=False)
            basis = vt[:2].T                       # [d, 2]
            if basis.shape[1] < 2:
                basis = np.pad(basis, ((0, 0), (0, 2 - basis.shape[1])))
            total = float(np.sum(s ** 2))
            explained[layer] = float(np.sum(s[:2] ** 2) / total) if total > 0 else 1.0
            az = w @ basis
        else:
            az = np.tile([1.0, 0.0], (n, 1))
            explained[layer] = 1.0
        az = _unit(az)
        pts = az * theta[layer][:, None]
        if prev is not None:
            pts = pts @ _procrustes_2d(pts, prev)
        xy[layer] = pts
        prev = pts
    return {"xy": xy, "theta": theta, "explained": explained, "cos": c}


# ---------------------------------------------------------------------------
# Geometry (metrics parquet, canonical ordering)
# ---------------------------------------------------------------------------


def geometry_curves(metrics: pd.DataFrame, n_boot: int = 5000, seed: int = 2026
                    ) -> Dict[str, object]:
    """Per-layer cosine top-1 and raw margin with turn-bootstrap CIs.

    ``metrics`` holds candidate rows (``word_type`` in target/black/tan, hint
    rows dropped) of the canonical ordering, columns ``row_id, layer,
    word_type, cosine_to_hint_mean, rank_mean``. Top-1 = the rank-1 candidate
    is a target (``analysis.tables.build_concordance_by_layer``); margin =
    mean cosine to the targets minus mean cosine to the non-targets
    (``*_layer_margins_mean_*.csv``'s ``mean_margin``).
    """
    from ..causal.analysis import bootstrap_means

    out = {"layer": [], "top1": [], "top1_lo": [], "top1_hi": [], "margin": [],
           "margin_lo": [], "margin_hi": [], "n": []}
    for layer, g in metrics.groupby("layer", sort=True):
        top = (g[g["rank_mean"] == 1].sort_values(["row_id", "word"], kind="stable")
               .drop_duplicates("row_id").set_index("row_id"))
        hits = (top["word_type"] == "target").astype(float)
        is_t = g["word_type"] == "target"
        mt = g[is_t].groupby("row_id")["cosine_to_hint_mean"].mean()
        mn = g[~is_t].groupby("row_id")["cosine_to_hint_mean"].mean()
        margin = (mt - mn).dropna()
        bt = bootstrap_means(hits.to_numpy(), n_boot=n_boot, seed=seed)
        bm = bootstrap_means(margin.to_numpy(), n_boot=n_boot, seed=seed)
        out["layer"].append(int(layer))
        out["top1"].append(float(hits.mean()))
        out["top1_lo"].append(float(np.quantile(bt, 0.025)))
        out["top1_hi"].append(float(np.quantile(bt, 0.975)))
        out["margin"].append(float(margin.mean()))
        out["margin_lo"].append(float(np.quantile(bm, 0.025)))
        out["margin_hi"].append(float(np.quantile(bm, 0.975)))
        out["n"].append(int(len(hits)))
    return out


def board_geometry(rows: pd.DataFrame, candidates: Sequence[str],
                   targets: Sequence[str], layers: Sequence[int]) -> Dict[str, object]:
    """One turn's cosine/rank of every candidate at every layer.

    ``rows`` are that turn's canonical metrics rows (candidates only).
    Arrays are candidate-major, aligned with ``candidates`` and ``layers``.
    """
    cos = np.full((len(candidates), len(layers)), np.nan)
    rank = np.full((len(candidates), len(layers)), np.nan)
    ci = {w: i for i, w in enumerate(candidates)}
    li = {int(l): j for j, l in enumerate(layers)}
    for r in rows.itertuples(index=False):
        i, j = ci.get(r.word), li.get(int(r.layer))
        if i is None or j is None:
            continue
        cos[i, j] = r.cosine_to_hint_mean
        rank[i, j] = r.rank_mean
    tset = set(targets)
    t_idx = [i for i, w in enumerate(candidates) if w in tset]
    best = (np.nanmin(rank[t_idx], axis=0) if t_idx else np.full(len(layers), np.nan))
    top_word = []
    for j in range(len(layers)):
        col = rank[:, j]
        k = np.flatnonzero(col == 1)
        top_word.append(candidates[int(k[0])] if k.size else None)
    return {"cos": cos, "rank": rank, "target_best_rank": best, "top1_word": top_word}


# ---------------------------------------------------------------------------
# Lens: vectorised candidate-restricted readout (lens_spec §5 rule)
# ---------------------------------------------------------------------------


def lens_logits(H: np.ndarray, W: np.ndarray, readout: Readout, layer: int,
                n_states: int, translators: Optional[TunedLens] = None) -> np.ndarray:
    """Logits for the rows of ``W`` (``[U, d]``) from states ``H`` (``[N, d]``).

    Same rule as ``lens.apply.compute_scores``: translate (tuned), then the
    final RMSNorm except at the last cached state, which is already
    post-norm, then the unembedding.
    """
    H = np.asarray(H, dtype=np.float32)
    if translators is not None:
        H = translators.translate(H, layer)
    if layer == n_states - 1:
        X = H
    else:
        X = rmsnorm_np(H, readout.norm_weight, readout.eps)
    return X @ np.asarray(W, dtype=np.float32).T


def candidate_scores(logits_u: np.ndarray, cols: Sequence[Sequence[int]]) -> np.ndarray:
    """Max over each candidate's variant columns; NaN for a candidate with none.

    ``logits_u`` is ``[U]`` (one board, one layer); ``cols[i]`` are the union
    columns of candidate ``i``'s first-subword variants (``readout.py``).
    """
    out = np.full(len(cols), np.nan)
    for i, c in enumerate(cols):
        if len(c):
            out[i] = float(np.max(logits_u[list(c)]))
    return out


def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """``lens.readout.rank_from_scores`` on an array: 1 = highest score, ties
    broken by candidate order (Python's stable sort), NaN scores rank -1."""
    scores = np.asarray(scores, dtype=float)
    ranks = np.full(scores.shape, -1, dtype=int)
    valid = np.flatnonzero(~np.isnan(scores))
    order = valid[np.argsort(-scores[valid], kind="stable")]
    ranks[order] = np.arange(1, order.size + 1)
    return ranks


class CandidateTables:
    """Per-board first-subword tables and their union, for vectorised scoring."""

    def __init__(self, tokenizer, boards: Mapping[int, Sequence[str]]):
        self.union: List[int] = []
        col_of: Dict[int, int] = {}
        self.cols: Dict[int, List[List[int]]] = {}
        for row_id, cands in boards.items():
            table = build_token_table(tokenizer, list(cands))
            board_cols = []
            for w in cands:
                cs = []
                for tid in table[w]:
                    if tid not in col_of:
                        col_of[tid] = len(self.union)
                        self.union.append(tid)
                    cs.append(col_of[tid])
                board_cols.append(cs)
            self.cols[int(row_id)] = board_cols

    def padded(self, row_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        """``[N, C, K]`` union columns and validity mask, boards in ``row_ids``
        order, padded to the largest pool (C) and variant count (K)."""
        boards = [self.cols[int(r)] for r in row_ids]
        C = max((len(b) for b in boards), default=1)
        K = max((len(c) for b in boards for c in b), default=1) or 1
        idx = np.zeros((len(boards), C, K), dtype=np.int64)
        mask = np.zeros((len(boards), C, K), dtype=bool)
        for i, b in enumerate(boards):
            for j, cs in enumerate(b):
                idx[i, j, :len(cs)] = cs
                mask[i, j, :len(cs)] = True
        return idx, mask


def score_boards(block_fn, row_ids: Sequence[int], tables: CandidateTables,
                 readout: Readout, n_states: int,
                 translators: Optional[TunedLens] = None, chunk: int = 512
                 ) -> Dict[int, np.ndarray]:
    """``{row_id: [n_cand, n_states]}`` candidate scores for every board.

    ``block_fn(i0, i1)`` returns the ``[i1 - i0, n_states, d]`` states of
    ``row_ids[i0:i1]`` (boards are read in chunks so a memory-mapped dump is
    read sequentially). Score = max over the candidate's variant logits
    (``readout.score_candidates``), NaN for a candidate without ids.
    """
    W = readout.lm_head[tables.union]
    sizes = [len(tables.cols[int(r)]) for r in row_ids]
    out = {int(r): np.full((sizes[i], n_states), np.nan) for i, r in enumerate(row_ids)}
    for i0 in range(0, len(row_ids), chunk):
        i1 = min(i0 + chunk, len(row_ids))
        part = row_ids[i0:i1]
        block = block_fn(i0, i1)
        idx, mask = tables.padded(part)
        rows = np.arange(len(part))[:, None, None]
        for layer in range(n_states):
            logits = lens_logits(block[:, layer, :], W, readout, layer, n_states, translators)
            g = np.where(mask, logits[rows, idx], -np.inf).max(axis=2)
            g[~mask.any(axis=2)] = np.nan
            for j, r in enumerate(part):
                out[int(r)][:, layer] = g[j, :sizes[i0 + j]]
    return out


def top_vocab(H: np.ndarray, readout: Readout, layer: int, n_states: int, k: int = 5,
              translators: Optional[TunedLens] = None, chunk: int = 16384
              ) -> Tuple[np.ndarray, np.ndarray]:
    """Top-``k`` vocabulary ids and logits per row of ``H`` over the full
    unembedding, in vocab chunks (the lm_head stays in its stored dtype)."""
    H = np.asarray(H, dtype=np.float32)
    if translators is not None:
        H = translators.translate(H, layer)
    X = H if layer == n_states - 1 else rmsnorm_np(H, readout.norm_weight, readout.eps)
    best_v = np.full((X.shape[0], k), -np.inf, dtype=np.float32)
    best_i = np.zeros((X.shape[0], k), dtype=np.int64)
    V = readout.lm_head.shape[0]
    for lo in range(0, V, chunk):
        Wc = np.asarray(readout.lm_head[lo:lo + chunk], dtype=np.float32)
        lg = X @ Wc.T
        kk = min(k, lg.shape[1])
        idx = np.argpartition(-lg, kk - 1, axis=1)[:, :kk]
        vals = np.take_along_axis(lg, idx, axis=1)
        cat_v = np.concatenate([best_v, vals], axis=1)
        cat_i = np.concatenate([best_i, idx + lo], axis=1)
        sel = np.argsort(-cat_v, axis=1, kind="stable")[:, :k]
        best_v = np.take_along_axis(cat_v, sel, axis=1)
        best_i = np.take_along_axis(cat_i, sel, axis=1)
    return best_i, best_v


# ---------------------------------------------------------------------------
# Prompt tokens and their roles (the causal pipeline's own basis)
# ---------------------------------------------------------------------------


def measurement(tokenizer, prompt: str, generated_text, generated_word) -> Tuple[str, int]:
    """``(suffix, p_star)`` exactly as ``causal.stages._Context.measurement``:
    the recorded generation is teacher-forced when its answer word can be
    located, else ``("", -1)`` (read at the generating position)."""
    if not isinstance(generated_text, str) or not isinstance(generated_word, str):
        return "", -1
    position = answer_position(tokenizer, prompt, generated_text, generated_word)
    if position is None:
        return "", -1
    return generated_text, int(position)


def token_role_map(tokenizer, prompt: str, suffix: str, p_star: int, *, hint: str,
                   candidates: Sequence[str], clean_target: str,
                   donor_target: Optional[str]) -> Dict[str, object]:
    """Token texts of ``prompt + suffix`` with the patching grid's role per token.

    Roles come from ``causal.basis.role_of_each_token`` over the scored
    sequence (prompt + teacher-forced generation), the derived roles
    (``p_read``, ``scaffold``, ``list_end``, ``question_tail``, ``cand_all``)
    from ``causal.grid.grid_role_positions``, and the per-candidate spans the
    rotation moves from ``causal.basis.span_positions``; indices are
    hidden-state indices (BOS included). ``donor_target=None`` (no pair)
    leaves every non-target candidate in ``cand_other``.
    """
    text = prompt + suffix
    enc = tokenizer(text, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offsets = [tuple(int(x) for x in o) for o in enc["offset_mapping"]]
    n = len(ids)
    n_prompt = len(tokenizer(prompt)["input_ids"])
    roles = role_of_each_token(
        tokenizer, prompt, hint=str(hint), candidates=[str(c) for c in candidates],
        clean_target=str(clean_target),
        donor_target="\x00" if donor_target is None else str(donor_target),
        n_positions=n)
    p_read = readout_index(p_star)
    p_abs = p_read if p_read >= 0 else n - 1
    eol = end_of_list_positions(tokenizer, prompt, hint=str(hint),
                                candidates=[str(c) for c in candidates])
    derived = grid_role_positions(role_positions(roles), p_abs,
                                  ("p_read", "scaffold", "list_end", "question_tail",
                                   "cand_all"), eol)
    pieces = []
    for tid, (s, e) in zip(ids, offsets):
        pieces.append(text[s:e] if e > s else tokenizer.convert_ids_to_tokens(int(tid)))
    spans = span_positions(tokenizer, prompt, hint=str(hint),
                           candidates=[str(c) for c in candidates])
    return {
        "text": pieces,
        "role": [ROLES[int(r)] for r in roles],
        "n_prompt": int(n_prompt),
        "p_star": int(p_star) if p_star is not None and p_star > 0 else None,
        "p_read": int(p_abs),
        "p_read_resolved": bool(p_read >= 0),
        "derived": {k: [int(p) for p in v] for k, v in derived.items()},
        "spans": {k: [int(a), int(b)] for k, (a, b) in spans.items()},
    }


# ---------------------------------------------------------------------------
# Rotation summaries
# ---------------------------------------------------------------------------

HORIZONS = ("p1", "p2", "p4", "final")
PERSIST_NAMES = ("cos_target", "cos_donor", "cos_pool_mean", "cos_spread", "target_top1")


def per_turn_share(ld_clean, ld_corrupt, ld_intervened) -> np.ndarray:
    """Per-turn share of the logit difference removed,
    ``(LD_clean - LD_int) / (LD_clean - LD_corrupt)``; NaN on a degenerate
    denominator (same threshold as ``causal.metrics``). The paper's effect
    is the RATIO OF SUMS over turns, not the mean of these."""
    from ..causal.metrics import _DEGENERATE

    c = np.asarray(ld_clean, dtype=float)
    k = np.asarray(ld_corrupt, dtype=float)
    i = np.asarray(ld_intervened, dtype=float)
    den = c - k
    out = np.full(den.shape, np.nan)
    ok = np.isfinite(den) & (np.abs(den) >= _DEGENERATE) & np.isfinite(i)
    out[ok] = (c[ok] - i[ok]) / den[ok]
    return out


def persistence_summary(df: pd.DataFrame) -> List[Dict[str, object]]:
    """Mean persistence columns per (start layer, arm, alpha): the spread
    (SD) of the hint-to-candidate cosines, the target's top-1 rate and the
    target's advantage over the pool mean at l+1, l+2, l+4 and the top state,
    intervened vs clean at the same depth."""
    if f"cos_spread_{HORIZONS[0]}" not in df.columns:
        return []
    rows = []
    for (layer, arm, alpha), g in df.groupby(["layer", "arm", "alpha"], sort=True):
        rec = {"layer": int(layer), "arm": str(arm), "alpha": float(alpha), "n": int(len(g)),
               "horizon": list(HORIZONS)}
        for suffix, tag in (("", ""), ("_clean", "_clean")):
            rec[f"spread{tag}"] = [g[f"cos_spread_{h}{suffix}"].mean() for h in HORIZONS]
            rec[f"target_top1{tag}"] = [g[f"target_top1_{h}{suffix}"].astype(float).mean()
                                        for h in HORIZONS]
            rec[f"target_advantage{tag}"] = [
                (g[f"cos_target_{h}{suffix}"] - g[f"cos_pool_mean_{h}{suffix}"]).mean()
                for h in HORIZONS]
        rec["horizon_layer"] = [g[f"persist_{h}_layer"].dropna().iloc[0]
                                if g[f"persist_{h}_layer"].notna().any() else None
                                for h in HORIZONS]
        rows.append(rec)
    return rows


def cumulative_control_valid(cum: pd.DataFrame, tol: float = 1e-6) -> Tuple[bool, str]:
    """Is the cumulative run's displacement control distance-matched?

    Valid only when the run recorded ``moved_total`` (code ``d8d0834`` on)
    and the control moved the pooled candidates as far as equalise did on
    every (turn, start layer)."""
    if "moved_total" not in cum.columns:
        return False, ("no moved_total column: run predates the distance-matched control "
                       "(codenames d8d0834); its displacement arm re-derived a full-size "
                       "move at every hooked layer and is NOT a valid control")
    key = ["row_id", "layer", "alpha"]
    eq = cum[cum["arm"] == "equalise"].set_index(key)["moved_total"]
    di = cum[cum["arm"] == "displacement"].set_index(key)["moved_total"]
    common = eq.index.intersection(di.index)
    if not len(common):
        return False, "no displacement rows to compare"
    rel = np.abs(di.loc[common] - eq.loc[common]) / np.maximum(np.abs(eq.loc[common]), 1e-12)
    worst = float(np.nanmax(rel.to_numpy()))
    if worst <= tol:
        return True, f"moved_total(displacement)/moved_total(equalise) = 1 (max rel. dev. {worst:.1e})"
    return False, f"displacement moved a different distance than equalise (max rel. dev. {worst:.3g})"
