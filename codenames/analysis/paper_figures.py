"""Figure builders for the ICLR 2027 paper.

Each ``fig_*`` function takes tidy DataFrames (the CSVs under ``output/analysis``
and ``output/lens_analysis``), writes one PDF and returns its ``Path``. Styling
is inherited from :mod:`codenames.analysis.figures` so every model keeps the one
colour/marker it has everywhere else. Panels are designed at the ICLR text
width; the printed point sizes are the ones set here.

Run from the repo root, e.g.::

    python -m codenames.analysis.paper_figures --fig geometry \
        --out ../Thesis-Writing/iclr2027/figures/F2_geometry.pdf
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .equalise_io import read_equalise

from .figures import (
    DEPTH_LABEL,
    PAPER_W,
    _letter,
    _line,
    _model_handles,
    _ordered_models,
    _paper_fig,
    _top_legend,
    model_style,
)

DECODERS: Sequence[str] = ("mistral", "qwen")
DECODER_NULL = "random_qwen"
# Decoders the patching experiments were run on. --fig triangulation refuses
# to draw one of these without its patch curves (it used to fall back to the
# two correlational curves silently).
PATCHED_DECODERS: Sequence[str] = ("mistral", "qwen")


# ---------------------------------------------------------------------------
# Curve annotation helpers
# ---------------------------------------------------------------------------

def find_humps(y: np.ndarray) -> Dict[str, int]:
    """Indices of the two largest interior local maxima and the trough between.

    A local maximum is a point strictly above both neighbours (endpoints
    excluded). The two with the largest values are returned in depth order as
    ``hump1`` and ``hump2``; ``trough`` is the argmin strictly between them.
    Curves with fewer than two interior maxima return the single maximum as
    ``hump1`` and ``None`` elsewhere, so callers can annotate what exists.
    """
    y = np.asarray(y, dtype=float)
    idx = [i for i in range(1, len(y) - 1) if y[i] > y[i - 1] and y[i] > y[i + 1]]
    if len(idx) < 2:
        return {"hump1": int(np.argmax(y)), "hump2": None, "trough": None}
    top = sorted(sorted(idx, key=lambda i: y[i], reverse=True)[:2])
    h1, h2 = top
    trough = h1 + 1 + int(np.argmin(y[h1 + 1:h2])) if h2 - h1 > 1 else None
    return {"hump1": int(h1), "hump2": int(h2), "trough": trough}



def hump_ranges(y: np.ndarray, frac: float = 0.6) -> Dict[str, tuple]:
    """Contiguous layer ranges of the two humps: layers around each hump
    maximum at which ``y`` exceeds the trough by at least ``frac`` of that
    hump's height above the trough. Returns {'hump1': (lo, hi), 'hump2': (lo, hi)}
    (inclusive), or None entries when a hump is absent."""
    y = np.asarray(y, dtype=float)
    h = find_humps(y)
    if h["hump2"] is None or h["trough"] is None:
        return {"hump1": None, "hump2": None}
    trough = y[h["trough"]]
    out = {}
    for key in ("hump1", "hump2"):
        pk = h[key]; thr = trough + frac * (y[pk] - trough)
        lo = pk
        while lo - 1 >= 0 and y[lo - 1] >= thr:
            lo -= 1
        hi = pk
        while hi + 1 < len(y) and y[hi + 1] >= thr:
            hi += 1
        out[key] = (int(lo), int(hi))
    return out


def _mark_hump(ax, x: float, y: float, label: str, color: str, *, dy: float = 0.06) -> None:
    ax.plot([x], [y], marker="v", markersize=4.5, color=color, zorder=5,
            markeredgecolor="white", markeredgewidth=0.4)
    ax.annotate(label, (x, y), xytext=(0, 5), textcoords="offset points",
                ha="center", va="bottom", fontsize=5.5, color=color)


# ---------------------------------------------------------------------------
# F2 — geometry: two humps and a collapse
# ---------------------------------------------------------------------------

def fig_geometry(conc_by_layer: pd.DataFrame, margins: pd.DataFrame,
                 confound: pd.DataFrame, conc_summary: pd.DataFrame, *,
                 out_path: os.PathLike, pooling: str = "mean",
                 condition: str = "no_social", panels: str = "abcd",
                 human_accuracy: Optional[float] = None,
                 panel_b_models: Optional[Sequence[str]] = None,
                 panel_a_models: Optional[Sequence[str]] = None,
                 exclude_models: Sequence[str] = ()) -> Path:
    """(a) decoder g(l) with humps, generation reference lines and the
    random-init null; (b) anisotropy-adjusted margin, all models; (c) mean
    pairwise-cosine anisotropy, all models; (d) positional confound rho.
    ``panels="ab"`` renders the one-row version, ``panels="a"`` the single
    main-text panel. ``panel_a_models`` overrides the decoders drawn in (a)
    (e.g. to add a base variant in the appendix); the null is always drawn.
    ``exclude_models`` are left out of panels (b) to (d).
    """
    two_rows = panels == "abcd"
    single = panels == "a"
    a_models = tuple(panel_a_models) if panel_a_models else DECODERS
    if two_rows:
        plt = _paper_fig((PAPER_W, 4.6))
        fig, axes = plt.subplots(2, 2, figsize=(PAPER_W, 4.6))
        ax_a, ax_b, ax_c, ax_d = axes.ravel()
    elif single:
        plt = _paper_fig((PAPER_W * 0.62, 2.05))
        fig, ax_a = plt.subplots(1, 1, figsize=(PAPER_W * 0.62, 2.05))
        ax_b = ax_c = ax_d = None
    else:
        plt = _paper_fig((PAPER_W, 2.15))
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(PAPER_W, 2.15))
        ax_c = ax_d = None

    # (a) geometric top-1 for the decoders + null --------------------------
    conc = conc_by_layer[(conc_by_layer["pooling"] == pooling)
                         & (conc_by_layer["condition"] == condition)]
    for m in (*a_models, DECODER_NULL):
        sub = conc[conc["model"] == m].sort_values("layer")
        if sub.empty:
            continue
        x = sub["layer_frac"].to_numpy()
        y = sub["top1_accuracy"].to_numpy()
        _line(ax_a, x, y, m)
        if m == DECODER_NULL:
            continue
        s = model_style(m)
        h = find_humps(y)
        for key in ("hump1", "hump2"):
            i = h[key]
            if i is not None:
                _mark_hump(ax_a, x[i], y[i], f"L{int(sub['layer'].iloc[i])}", s["color"])
        ref = conc_summary[(conc_summary["model"] == m)
                           & (conc_summary["condition"] == condition)]
        if not ref.empty:
            ax_a.axhline(float(ref["generation_accuracy"].iloc[0]),
                         color=s["color"], ls=":", lw=0.7, alpha=0.7, zorder=0)
    if human_accuracy is not None:
        ax_a.axhline(human_accuracy, color="#333333", ls="-", lw=0.6, alpha=0.6, zorder=0)
        ax_a.annotate("human guessers", (0.01, human_accuracy), xytext=(2, 2),
                      textcoords="offset points", fontsize=5.5, color="#333333", va="bottom")
    ax_a.set_ylabel("P(cosine top-1 is a target)")
    ax_a.set_ylim(0, 0.76)
    ax_a.text(0.99, 0.97, "dotted: generation accuracy", transform=ax_a.transAxes,
              ha="right", va="top", fontsize=5.5, color="#555555")

    # (b), (c) margins and anisotropy for every model ---------------------
    mg = margins[(margins["pooling_method"] == pooling)
                 & (margins["condition"] == condition)]
    models = [m for m in _ordered_models(pd.concat([mg[["model"]], confound[["model"]]]))
              if m not in set(exclude_models)]
    b_models = list(panel_b_models) if panel_b_models else models
    for m in models:
        sub = mg[mg["model"] == m].sort_values("layer_frac")
        if sub.empty:
            continue
        if ax_b is not None and m in b_models:
            _line(ax_b, sub["layer_frac"].to_numpy(), sub["adjusted_margin"].to_numpy(), m)
        if ax_c is not None:
            _line(ax_c, sub["layer_frac"].to_numpy(), sub["mean_anisotropy"].to_numpy(), m)
    if ax_b is not None:
        ax_b.axhline(0, lw=0.5, color="#bbbbbb", zorder=0)
        ax_b.set_ylabel("Anisotropy-adjusted margin")
    if ax_c is not None:
        ax_c.set_ylabel("Mean pairwise cosine (anisotropy)")
        ax_c.set_ylim(0, 1)

    # (d) positional confound ---------------------------------------------
    if ax_d is not None:
        for m in models:
            sub = confound[confound["model"] == m].sort_values("layer_frac")
            if sub.empty:
                continue
            _line(ax_d, sub["layer_frac"].to_numpy(), sub["mean_rho"].to_numpy(), m)
        ax_d.axhline(0, lw=0.5, color="#bbbbbb", zorder=0)
        ax_d.set_ylabel(r"Spearman $\rho$(position, cosine)")

    live = [ax for ax in (ax_a, ax_b, ax_c, ax_d) if ax is not None]
    for ax, letter in zip(live, "abcd"):
        ax.set_xlabel(DEPTH_LABEL)
        ax.set_xlim(0, 1)
        if len(live) > 1:        # a lone panel needs no letter
            _letter(ax, letter)
    if single:
        legend_models = [m for m in (*a_models, DECODER_NULL)
                         if not conc[conc["model"] == m].empty]
        _top_legend(fig, _model_handles(legend_models), ncol=3)
        fig.tight_layout(rect=(0, 0, 1, 0.84))
    else:
        legend_models = list(models if two_rows else b_models)
        if two_rows:
            legend_models += [m for m in a_models if m not in legend_models
                              and not conc[conc["model"] == m].empty]
        _top_legend(fig, _model_handles(legend_models), ncol=4 if two_rows else 7)
        fig.tight_layout(rect=(0, 0, 1, 0.91 if two_rows else 0.86))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def emergence_depth(y: np.ndarray, frac: float = 0.9) -> int:
    """First layer index at which ``y`` reaches ``frac`` of its final value
    (the lens spec's emergence-depth rule)."""
    y = np.asarray(y, dtype=float)
    thr = frac * y[-1]
    hits = np.flatnonzero(y >= thr)
    return int(hits[0]) if len(hits) else int(len(y) - 1)


# ---------------------------------------------------------------------------
# F3 — lens: only the second hump decodes the answer
# ---------------------------------------------------------------------------

_LENS_LS = {"raw": "-", "tuned": "--"}


def fig_lens(curves: pd.DataFrame, shuffle: pd.DataFrame, conc_by_layer: pd.DataFrame, *,
             out_path: os.PathLike, models: Sequence[str] = DECODERS,
             null_model: str = DECODER_NULL, pooling: str = "mean",
             condition: str = "no_social") -> Path:
    """One panel per decoder, absolute layer axis: candidate-restricted lens
    top-1 at p_read (raw solid, tuned dashed, CI bands), the geometric curve
    g(l) in grey behind, the random-init and shuffled-label nulls as flat bands,
    and the raw-lens emergence depth marked.
    """
    plt = _paper_fig((PAPER_W, 2.5))
    fig, axes = plt.subplots(1, len(models), figsize=(PAPER_W, 2.5), sharey=True)
    axes = np.atleast_1d(axes)
    conc = conc_by_layer[(conc_by_layer["pooling"] == pooling)
                         & (conc_by_layer["condition"] == condition)]
    null = curves[(curves["model"] == null_model) & (curves["lens"] == "raw")]
    for ax, m, letter in zip(axes, models, "abcdefg"):
        s = model_style(m)
        g = conc[conc["model"] == m].sort_values("layer")
        if not g.empty:
            ax.plot(g["layer"], g["top1_accuracy"], color="#9a9a9a", lw=1.0,
                    marker="o", markersize=1.8, zorder=1)
        # nulls as flat bands (both are flat within 0.06-0.08 at every layer)
        if not null.empty:
            ax.axhspan(float(null["top1"].min()), float(null["ci_hi"].max()),
                       color=s["color"], alpha=0.10, lw=0, zorder=0)
        sh = shuffle[shuffle["model"] == m]
        if not sh.empty:
            ax.axhline(float(sh["top1_p97_5"].max()), color="#444444", lw=0.6,
                       ls=":", zorder=1)
        for lens, ls in _LENS_LS.items():
            c = curves[(curves["model"] == m) & (curves["lens"] == lens)].sort_values("layer")
            if c.empty:
                continue
            x = c["layer"].to_numpy(); y = c["top1"].to_numpy()
            ax.fill_between(x, c["ci_lo"], c["ci_hi"], color=s["color"], alpha=0.18, lw=0)
            ax.plot(x, y, color=s["color"], ls=ls, lw=1.1, marker=s["marker"],
                    markersize=2.2, markevery=1, zorder=3,
                    markerfacecolor=s["color"] if lens == "raw" else "white")
            if lens == "raw":
                d = emergence_depth(y)
                ax.axvline(x[d], color=s["color"], lw=0.6, ls="-.", zorder=1)
                ax.annotate(f"emergence L{int(x[d])}", (x[d], 0.02), xytext=(3, 0),
                            textcoords="offset points", fontsize=5.5, color=s["color"],
                            ha="left", va="bottom")
        if not g.empty:
            h = find_humps(g["top1_accuracy"].to_numpy())
            for key in ("hump1", "hump2"):
                i = h[key]
                if i is not None:
                    xl = int(g["layer"].iloc[i]); yl = float(g["top1_accuracy"].iloc[i])
                    ax.plot([xl], [yl], marker="v", markersize=4, color="#9a9a9a", zorder=4,
                            markeredgecolor="white", markeredgewidth=0.4)
        ax.set_title(s["label"], fontsize=7, pad=2)
        ax.set_xlabel("Layer")
        ax.set_xlim(0, int(curves[curves["model"] == m]["layer"].max()))
        ax.set_ylim(0, 0.8)
        _letter(ax, letter)
    axes[0].set_ylabel("P(top-1 candidate is a target)")

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [
        Line2D([0], [0], color="#333333", ls="-", lw=1.1, label="raw lens at $p_{read}$"),
        Line2D([0], [0], color="#333333", ls="--", lw=1.1, label="tuned lens at $p_{read}$"),
        Line2D([0], [0], color="#9a9a9a", lw=1.0, marker="o", markersize=2, label="cosine $g(\\ell)$ (peaks $\\blacktriangledown$)"),
        Patch(facecolor="#888888", alpha=0.25, label="random-init decoder"),
        Line2D([0], [0], color="#444444", ls=":", lw=0.6, label="shuffled labels, 97.5th pct"),
    ]
    _top_legend(fig, handles, ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# F4 — patching: where the hint matters and where the answer forms
# ---------------------------------------------------------------------------

from ..causal.basis import ROLES  # noqa: E402  (role order of the scan grid)
from ..viz.style import OKABE_ITO  # noqa: E402

ROLE_STYLE = {
    "hint":        {"label": "hint span",           "color": OKABE_ITO["bluish_green"],   "marker": "o"},
    "cand_target": {"label": "candidate (target)",  "color": OKABE_ITO["sky_blue"],       "marker": "v"},
    "cand_donor":  {"label": "candidate (counterfactual)",  "color": OKABE_ITO["orange"],         "marker": "s"},
    "generation":  {"label": "answer positions",    "color": OKABE_ITO["reddish_purple"], "marker": "D"},
    "scaffold":    {"label": "generated tokens before $p_{read}$", "color": OKABE_ITO["vermillion"], "marker": "P"},
    "p_read":      {"label": "$p_{read}$ alone",    "color": "#000000",                   "marker": "X"},
    "final":       {"label": "last prompt token", "color": OKABE_ITO["blue"],           "marker": "^"},
}
# Prompt positions the original grid left out (``causal-patch --grid --roles
# untested``). Drawn only when such a run is merged in (``--grid-merge-suffixes``);
# the Okabe-Ito palette is spent on the roles above, so these are greys with
# their own markers.
ROLE_STYLE.update({
    "post_hint":     {"label": "post-hint scaffold",   "color": "#4d4d4d", "marker": "<"},
    "list_scaffold": {"label": "list scaffold",        "color": "#6b6b6b", "marker": ">"},
    "cand_other":    {"label": "candidates (other)",   "color": "#8a8a8a", "marker": "h"},
    "question":      {"label": "question (all)",       "color": "#a6a6a6", "marker": "*"},
    "list_end":      {"label": "end of list",          "color": "#262626", "marker": "d"},
    "question_tail": {"label": "template before $p_{gen}$", "color": "#595959", "marker": "p"},
})
NULL_STYLE = {"label": "random-position baseline (count-matched)", "color": "#888888"}


def confirmatory_curve(effects: pd.DataFrame, *, width: int = 1, n_boot: int = 2000,
                       seed: int = 2026) -> pd.DataFrame:
    """Per-(layer, role) mean normalised patch effect with a cluster bootstrap
    over turns (95%). Non-finite effects (turns with a degenerate denominator
    or a missing role) are dropped and the surviving count is reported."""
    rng = np.random.default_rng(seed)
    d = effects[(effects["width"] == width) & np.isfinite(effects["effect"])]
    rows = []
    for (layer, role), g in d.groupby(["layer", "role"]):
        x = g["effect"].to_numpy(dtype=float)
        n = len(x)
        idx = rng.integers(0, n, (n_boot, n))
        boot = x[idx].mean(axis=1)
        rows.append({"layer": int(layer), "role": role, "n": n, "e": float(x.mean()),
                     "median": float(np.median(x)),
                     "lo": float(np.percentile(boot, 2.5)),
                     "hi": float(np.percentile(boot, 97.5))})
    return pd.DataFrame(rows).sort_values(["layer", "role"]).reset_index(drop=True)


def redundant_roles(cur: pd.DataFrame, tol: float = 1e-9) -> set:
    """Roles not worth drawing for a word-first model: when the ``final``
    (generating-position) curve coincides with ``p_read`` at every layer the
    readout *is* the generating position, so ``final`` duplicates ``p_read`` and
    the ``generation`` role (answer tokens) lies after the readout and is zero
    by construction. Returns the set to drop (empty otherwise)."""
    f = cur[cur["role"] == "final"].set_index("layer")["e"]
    p = cur[cur["role"] == "p_read"].set_index("layer")["e"]
    if f.empty or p.empty:
        return set()
    common = f.index.intersection(p.index)
    if len(common) and float((f.loc[common] - p.loc[common]).abs().max()) < tol:
        return {"final", "generation"}
    return set()


def grid_curve(grid: pd.DataFrame, nulls: pd.DataFrame, *, width: int = 1,
               n_boot: int = 2000, seed: int = 2026, min_share: float = 0.05) -> tuple:
    """``(curve, null_band)`` for the role x layer grid (``causal-patch --grid``).

    ``curve`` is ``confirmatory_curve`` over every grid role; ``null_band`` is
    the per-layer mean of the matched random-site null pooled over token
    counts (one value per turn: the mean over that turn's null draws), with a
    turn-bootstrap CI. NaN cells (roles absent from a turn) are dropped and the
    surviving count ``n`` reported. A role present on fewer than ``min_share`` of the
    turns of the best-covered role at every layer (Llama's scaffold: the answer opens with the word) is
    left out rather than drawn from a handful of turns.
    """
    curve = confirmatory_curve(grid, width=width, n_boot=n_boot, seed=seed)
    keep = curve.groupby("role")["n"].transform("max") >= min_share * curve["n"].max()
    curve = curve[keep].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    d = nulls[(nulls["width"] == width) & np.isfinite(nulls["effect"])]
    # A merged grid (causal.grid.merge_grid_runs) carries the nulls of every
    # run; the band stays the original run's, so adding roles does not move it.
    if "run" in d.columns and (d["run"] == "base").any():
        d = d[d["run"] == "base"]
    rows = []
    for layer, g in d.groupby("layer"):
        per_turn = g.groupby("row_id")["effect"].mean().to_numpy(dtype=float)
        n = len(per_turn)
        idx = rng.integers(0, n, (n_boot, n))
        boot = per_turn[idx].mean(axis=1)
        rows.append({"layer": int(layer), "n": n, "e": float(per_turn.mean()),
                     "lo": float(np.percentile(boot, 2.5)),
                     "hi": float(np.percentile(boot, 97.5))})
    return curve, pd.DataFrame(rows).sort_values("layer").reset_index(drop=True)


def load_merged_grid(base: str, model: str, condition: str, dsuf: str,
                     merge_suffixes: str = "") -> tuple:
    """``(grid, nulls)`` for one model, with any suffixed grid runs merged in.

    The original grid is ``{model}_causal_effects_grid_counterfactual_{condition}``;
    a run written with ``causal-patch --output-suffix S`` is
    ``..._counterfactual_S_{condition}``. Merging goes through
    ``causal.grid.merge_grid_runs``, which refuses runs over different turns
    or with overlapping cells.
    """
    from ..causal.grid import merge_grid_runs

    def names(suffix):
        tag = f"{suffix}_" if suffix else ""
        return (os.path.join(base, f"{model}_causal_effects_grid_counterfactual_{tag}{condition}{dsuf}.parquet"),
                os.path.join(base, f"{model}_causal_nulls_counterfactual_{tag}{condition}{dsuf}.parquet"))

    suffixes = [s.strip() for s in str(merge_suffixes or "").split(",") if s.strip()]
    g, nl = names("")
    if not suffixes:
        return pd.read_parquet(g), pd.read_parquet(nl)
    runs = [("", pd.read_parquet(g), pd.read_parquet(nl))]
    for suffix in suffixes:
        sg, sn = names(suffix)
        if not (os.path.exists(sg) and os.path.exists(sn)):
            raise SystemExit(f"--grid-merge-suffixes: {sg} or {sn} is missing")
        runs.append((suffix, pd.read_parquet(sg), pd.read_parquet(sn)))
    return merge_grid_runs(runs)


def fig_causal(per_model: Dict[str, tuple], conc_by_layer: pd.DataFrame,
               emergence: Dict[str, int], *, out_path: os.PathLike,
               scan_clip: float = 1.5, pooling: str = "mean",
               condition: str = "no_social",
               grids: Optional[Dict[str, tuple]] = None,
               direction: str = "denoise", layout: str = "both") -> Path:
    """Per model, two panels: (left) the attribution scan over layer x role,
    clipped at ``scan_clip`` (screening only); (right) real-patch effects by
    role with cluster-bootstrap CIs, the two geometric humps as grey bands and
    the lens emergence depth dash-dotted.

    ``per_model`` maps model key -> (scan grid ndarray[layers, roles], effects
    DataFrame with columns layer, role, width, row_id, effect). When ``grids``
    supplies ``(grid, nulls)`` for a model, the right panel shows the FULL
    role x layer grid (every role at every layer, no untested cells) with the
    matched random-site null as a grey band, instead of the top-scan-site
    effects.
    """
    grids = grids or {}
    n = len(per_model)
    if layout == "both":
        plt = _paper_fig((PAPER_W, 2.15 * n))
        fig, axes = plt.subplots(n, 2, figsize=(PAPER_W, 2.15 * n), squeeze=False,
                                 gridspec_kw={"width_ratios": [1.0, 1.6]})
    else:
        plt = _paper_fig((PAPER_W, 2.2))
        fig, row_axes = plt.subplots(1, n, figsize=(PAPER_W, 2.2), squeeze=False,
                                     sharey=(layout == "curves"))
        # build a 2-column view so the loop below stays unchanged
        import matplotlib.pyplot as _plt  # noqa: F401
        dummy = [_plt.figure().add_subplot(111) for _ in range(n)]
        if layout == "curves":
            axes = np.array([[dummy[i], row_axes[0][i]] for i in range(n)], dtype=object)
        else:
            axes = np.array([[row_axes[0][i], dummy[i]] for i in range(n)], dtype=object)
    conc = conc_by_layer[(conc_by_layer["pooling"] == pooling)
                         & (conc_by_layer["condition"] == condition)]
    letters = iter("abcdefgh")
    for row, (m, (scan, effects)) in zip(axes, per_model.items()):
        ax_h, ax_c = row
        s = model_style(m)
        # heatmap of the screening scan (absent for a model patched only on
        # the grid; the curves layout draws it nowhere) ---------------------
        if scan is None and layout != "curves":
            raise ValueError(f"{m}: no attribution scan; use --layout curves")
        grid = np.clip(np.asarray(scan if scan is not None else np.zeros((1, len(ROLES))),
                                  dtype=float), 0, scan_clip)
        shown = [i for i, r in enumerate(ROLES) if r not in ("prefix",)]
        im = ax_h.imshow(grid[:, shown], aspect="auto", origin="lower",
                         cmap="Blues", vmin=0, vmax=scan_clip)
        ax_h.set_xticks(range(len(shown)))
        pretty = {"hint": "hint span", "post_hint": "post-hint", "list_scaffold": "list scaffold",
                  "cand_target": "cand. (target)", "cand_donor": "cand. (counterf.)",
                  "cand_other": "cand. (other)", "question": "question",
                  "final": "generating pos.", "generation": "answer pos."}
        ax_h.set_xticklabels([pretty.get(ROLES[i], ROLES[i]) for i in shown],
                             fontsize=5, rotation=90)
        ax_h.set_ylabel("Layer")
        ax_h.set_title(f"{s['label']}: attribution scan (screening)", fontsize=6, pad=2, loc="right")
        cb = ax_h.figure.colorbar(im, ax=ax_h, fraction=0.05, pad=0.02)
        cb.ax.tick_params(labelsize=5)
        cb.set_label(f"first-order score (clipped at {scan_clip:g})", fontsize=5.5)
        _letter(ax_h, next(letters))
        # confirmatory curve ------------------------------------------------
        null_band = None
        if m in grids:
            cur, null_band = grid_curve(grids[m][0], grids[m][1], width=1)
        else:
            cur = confirmatory_curve(effects, width=1)
        g = conc[conc["model"] == m].sort_values("layer")
        if not g.empty:
            rng_ = hump_ranges(g["top1_accuracy"].to_numpy())
            for key in ("hump1", "hump2"):
                r = rng_[key]
                if r is not None:
                    lo = int(g["layer"].iloc[r[0]]); hi = int(g["layer"].iloc[r[1]])
                    ax_c.axvspan(lo - 0.5, hi + 0.5, color="#e4e4e4", lw=0, zorder=0)
                    ax_c.annotate("cosine peak", ((lo + hi) / 2, 1.02), fontsize=5, ha="center",
                                  va="bottom", color="#666666")
        if m in emergence:
            ax_c.axvline(emergence[m], color=s["color"], lw=0.7, ls="-.", zorder=1)
            # vertical, just right of the line at mid-height: the band the
            # curves leave clear in both decoders (bottom-right label was
            # hidden under the inert curves or clipped at the axis edge)
            ax_c.annotate(f"lens at 90% of final, L{emergence[m]}", (emergence[m], 0.43),
                          xytext=(2, 0), textcoords="offset points", fontsize=5,
                          color=s["color"], ha="left", va="center", rotation=90)
        skip = redundant_roles(cur) if m in grids else set()
        for role, st in ROLE_STYLE.items():
            c = cur[cur["role"] == role]
            if c.empty or role in skip:
                continue
            ax_c.errorbar(c["layer"], c["e"], yerr=[c["e"] - c["lo"], c["hi"] - c["e"]],
                          fmt=st["marker"], color=st["color"], markersize=3, lw=0.9,
                          capsize=1.5, label=st["label"], zorder=3)
            # connect only consecutive tested layers; gaps stay gaps
            xs = c["layer"].to_numpy(); ys = c["e"].to_numpy()
            for i in range(len(xs) - 1):
                if xs[i + 1] - xs[i] == 1:
                    ax_c.plot(xs[i:i + 2], ys[i:i + 2], color=st["color"], lw=0.8,
                              alpha=0.6, zorder=2)
        if null_band is not None and not null_band.empty:
            ax_c.fill_between(null_band["layer"], null_band["lo"], null_band["hi"],
                              color=NULL_STYLE["color"], alpha=0.25, lw=0, zorder=1)
            ax_c.plot(null_band["layer"], null_band["e"], color=NULL_STYLE["color"],
                      lw=0.8, ls="--", label=NULL_STYLE["label"], zorder=2)
        ax_c.axhline(0, lw=0.5, color="#bbbbbb", zorder=0)
        ax_c.axhline(1, lw=0.5, color="#bbbbbb", ls=":", zorder=0)
        ax_c.set_xlabel("Layer")
        ax_c.set_ylabel("Share of answer destroyed $e_{nec}$" if direction == "noise"
                        else "Normalised patch effect $e$")
        ax_c.set_ylim(-0.1, 1.1)
        ax_c.set_xlim(-0.5, int(cur["layer"].max()) + 0.5)
        what = "necessity" if direction == "noise" else "real patches"
        title = (f"{what}, every role at every layer" if m in grids
                 else "real patches at the top-scan site per layer")
        ax_c.set_title(s["label"] if layout == "curves" and n > 2 else f"{s['label']}: {title}",
                       fontsize=6, pad=2, loc="right")
        # The grid legend has 8 entries; the only empty region of a grid
        # panel is the right-centre band (between the saturated answer
        # curves above and the inert candidate curves below).
        _letter(ax_c, next(letters))
    # One legend row for the whole figure: the grid panels carry eight
    # series and no in-panel placement stays clear of the curves.
    seen, handles = set(), []
    for row in axes:
        for h, lab in zip(*row[1].get_legend_handles_labels()):
            if lab not in seen:
                seen.add(lab); handles.append(h)
    if layout != "scan":       # the scan-only figure draws no curves
        _top_legend(fig, handles, ncol=4)
    if layout != "both":
        for d in dummy:
            plt.close(d.figure)
        used = axes[:, 1] if layout == "curves" else axes[:, 0]
        for i, ax in enumerate(used):
            _letter(ax, "abcdefgh"[i])
        if layout == "curves":
            for ax in axes[1:, 1]:
                ax.set_ylabel("")
    top = 0.93 if layout == "both" and n > 1 else (0.97 if layout == "scan" else 0.86)
    fig.tight_layout(rect=(0, 0, 1, top))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# F5 — triangulation overlay
# ---------------------------------------------------------------------------

def fig_triangulation(conc_by_layer: pd.DataFrame, lens_curves: pd.DataFrame,
                      effects_by_model: Dict[str, pd.DataFrame], *,
                      out_path: os.PathLike, models: Sequence[str] = DECODERS,
                      pooling: str = "mean", condition: str = "no_social",
                      shuffle: Optional[pd.DataFrame] = None,
                      null_model: str = DECODER_NULL, show_tuned: bool = True) -> Path:
    """One panel per decoder on an absolute layer axis: cosine g(l) (grey), raw
    lens L(l) at p_read (model colour), and the real patch effects for the hint
    span and the answer positions (role colours). Hump 1, trough, hump 2 and the
    output are annotated from g(l). Models without patching data show the two
    correlational curves only.
    """
    import matplotlib.patheffects as _pe
    plt = _paper_fig((PAPER_W, 2.15))
    fig, axes = plt.subplots(1, len(models), figsize=(PAPER_W, 2.15), sharey=True)
    axes = np.atleast_1d(axes)
    conc = conc_by_layer[(conc_by_layer["pooling"] == pooling)
                         & (conc_by_layer["condition"] == condition)]
    for ax, m, letter in zip(axes, models, "abcdefg"):
        s = model_style(m)
        g = conc[conc["model"] == m].sort_values("layer")
        if not g.empty:
            gx = g["layer"].to_numpy(); gy = g["top1_accuracy"].to_numpy()
            ax.plot(gx, gy, color="#9a9a9a", lw=1.1, marker="o", markersize=1.8,
                    label="cosine $g(\\ell)$", zorder=2)
            h = find_humps(gy)
            marks = [("peak 1", h["hump1"]), ("trough", h["trough"]),
                     ("peak 2", h["hump2"]), ("output", len(gy) - 1)]
            for name, i in marks:
                if i is None:
                    continue
                ax.annotate(name, (gx[i], gy[i]), xytext=(0, 6),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=5.2, color="#666666", zorder=6,
                            path_effects=[_pe.withStroke(linewidth=1.6, foreground="white")])
                ax.plot([gx[i]], [gy[i]], marker="v", markersize=3.5, color="#9a9a9a",
                        markeredgecolor="white", markeredgewidth=0.4, zorder=4)
        null = lens_curves[(lens_curves["model"] == null_model) & (lens_curves["lens"] == "raw")]
        if not null.empty:
            ax.axhspan(float(null["top1"].min()), float(null["ci_hi"].max()),
                       color="#888888", alpha=0.18, lw=0, zorder=0,
                       label="random-init lens" if m == models[0] else None)
        if shuffle is not None:
            sh = shuffle[shuffle["model"] == m]
            if not sh.empty:
                ax.axhline(float(sh["top1_p97_5"].max()), color="#444444", lw=0.6, ls=":",
                           zorder=1, label="shuffled labels (97.5th pct)" if m == models[0] else None)
        L = lens_curves[(lens_curves["model"] == m) & (lens_curves["lens"] == "raw")].sort_values("layer")
        if not L.empty:
            ax.fill_between(L["layer"], L["ci_lo"], L["ci_hi"], color=s["color"], alpha=0.18, lw=0)
            ax.plot(L["layer"], L["top1"], color=s["color"], lw=1.2, marker=s["marker"],
                    markersize=2.0, label="raw lens $L(\\ell)$ at $p_{read}$", zorder=3)
            d = emergence_depth(L["top1"].to_numpy())
            ax.axvline(int(L["layer"].iloc[d]), color=s["color"], lw=0.6, ls="-.", zorder=1)
        T = lens_curves[(lens_curves["model"] == m) & (lens_curves["lens"] == "tuned")].sort_values("layer")
        if show_tuned and not T.empty:
            ax.plot(T["layer"], T["top1"], color=s["color"], lw=0.9, ls="--", marker=s["marker"],
                    markersize=1.8, markerfacecolor="white", label="tuned lens", zorder=3)
        eff = effects_by_model.get(m)
        if eff is not None:
            cur = confirmatory_curve(eff, width=1)
            if "p_read" in set(cur["role"]):
                # Full grid available: the hint span, a single candidate span
                # and p_read alone, at every layer.
                roles = ("hint", "cand_target", "p_read")
            else:
                # Per-layer-locus run: `final` is the generating position,
                # which for a word-first decoder (Qwen) IS p_read.
                roles = ("hint", "cand_donor", "generation", "final")
            for role in roles:
                c = cur[cur["role"] == role]
                if c.empty:
                    continue
                st = ROLE_STYLE[role]
                ax.errorbar(c["layer"], c["e"], yerr=[c["e"] - c["lo"], c["hi"] - c["e"]],
                            fmt=st["marker"], color=st["color"], markersize=2.4, lw=0.7,
                            capsize=1.0, label=f"patch $e$: {st['label']}", zorder=3)
        else:
            ax.text(0.5, 0.92, "no patching run", transform=ax.transAxes, ha="center",
                    fontsize=6, color="#888888")
        ax.set_title(s["label"], fontsize=7, pad=2)
        ax.set_xlabel("Layer")
        ax.set_ylim(0, 1.05)
        ax.set_xlim(-0.5, (int(g["layer"].max()) if not g.empty else 32) + 0.5)
        if len(models) > 1:          # a lone panel needs no letter
            _letter(ax, letter)
    axes[0].set_ylabel("top-1 fraction / patch effect $e$")
    # Legend over ALL panels: a role tested in one decoder only (Qwen's
    # generating position) must still be named.
    seen, handles = set(), []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in seen:
                seen.add(lab); handles.append(h)
    _top_legend(fig, handles, ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 1: the closest word against the target and against the model's answer
# ---------------------------------------------------------------------------

EXAMPLE_TURN = {"model": "mistral", "row_id": 1105, "hint": "researcher", "target": "scientist",
                "layers": (0, 5, 12, 23, 32)}


def example_projection(output_root: str, model: str, row_id: int, layers: Sequence[int], *,
                       condition: str = "no_social", seed: int = 2026) -> list:
    """One turn's hint and candidate vectors at a few layers, projected jointly
    (UMAP on per-layer-centred unit vectors, as in the thesis exemplars), with
    each candidate's rank by cosine to the hint at that layer."""
    from ..viz import loader
    from .figures import _joint_layer_embedding
    rec = loader.resolve_model(output_root, model)
    cond = loader.load_condition(rec["dir"], rec["prefix"], condition, "mean")
    idx = cond["index"]
    panels = []
    for layer in layers:
        sel = idx[(idx["row_id"] == row_id) & (idx["layer"] == layer)]
        types = sel["word_type"].astype(str).to_numpy()
        words = sel["word"].astype(str).str.lower().to_numpy()
        vecs = cond["vectors"][sel.index.to_numpy()].astype(np.float64)
        u = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        h = int(np.flatnonzero(types == "hint")[0])
        cos = u @ u[h]
        cand = np.flatnonzero(types != "hint")
        order = cand[np.argsort(-cos[cand])]
        rank = {int(k): r + 1 for r, k in enumerate(order)}
        panels.append({"layer": int(layer), "types": types, "words": words, "vecs": vecs,
                       "hint": h, "rank": rank, "closest": int(order[0])})
    joint = _joint_layer_embedding([p["vecs"] for p in panels], seed=seed)
    starts = np.cumsum([0] + [len(p["vecs"]) for p in panels])
    for k, p in enumerate(panels):
        p["emb"] = joint[starts[k]:starts[k + 1]]
    return panels


def fig_agreement(agree: pd.DataFrame, panels: list, *, out_path: os.PathLike,
                  target: str, hint: str,
                  models: Sequence[str] = ("mistral", "qwen", "llama")) -> Path:
    """Top (a): one Mistral turn, the hint, the target (which is also the
    model's answer) and the closest word at five layers, in one joint UMAP
    frame. Bottom (b-d), per model: on parseable turns, how often the closest
    word is a target and how often it is the model's own answer (95% profile
    bands), the agreement expected if the two were independent given how often
    each is a target, and the uniform level."""
    H = 3.1
    plt = _paper_fig((PAPER_W, H))
    fig = plt.figure(figsize=(PAPER_W, H))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.3], hspace=0.75)
    top = outer[0].subgridspec(1, len(panels), wspace=0.06)
    allxy = np.vstack([p["emb"] for p in panels])
    pad = 0.1 * (allxy.max(axis=0) - allxy.min(axis=0))
    xlim = (allxy[:, 0].min() - 2.2 * pad[0], allxy[:, 0].max() + 3.2 * pad[0])
    ylim = (allxy[:, 1].min() - pad[1], allxy[:, 1].max() + pad[1])
    tcol, ccol = "#1f6f8b", "#b5651d"
    for k, p in enumerate(panels):
        ax = fig.add_subplot(top[0, k])
        e, w = p["emb"], p["words"]
        t = int(np.flatnonzero(w == target)[0])
        h, c = p["hint"], p["closest"]
        others = [i for i in range(len(w)) if i not in (h, t, c)]
        ax.scatter(e[others, 0], e[others, 1], s=5, color="#bdbdbd", lw=0, zorder=2)
        ax.scatter(*e[h], s=22, marker="D", color="#222222", zorder=4)
        ax.scatter(*e[t], s=18, color=tcol, zorder=4)
        ax.annotate("", xy=tuple(e[t]), xytext=tuple(e[h]),
                    arrowprops=dict(arrowstyle="-", lw=0.6, color=tcol, alpha=0.7), zorder=3)
        ax.annotate(hint, e[h], xytext=(0, 4), textcoords="offset points", fontsize=5.2,
                    va="bottom", ha="center", color="#222222", zorder=5)
        ax.annotate(target, e[t], xytext=(-4, 0), textcoords="offset points", fontsize=5.2,
                    va="center", ha="right", color=tcol, fontweight="bold", zorder=5)
        if c != t:
            ax.scatter(*e[c], s=18, color=ccol, zorder=4)
            ax.annotate(w[c], e[c], xytext=(2, -6), textcoords="offset points", fontsize=5.2,
                        va="top", ha="left", color=ccol, zorder=5)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#cccccc")
            sp.set_linewidth(0.6)
        r = p["rank"][t]
        ax.set_title(f"layer {p['layer']}: " + ("closest" if r == 1 else f"rank {r}"),
                     fontsize=6, pad=2)
        if k == 0:
            _letter(ax, "a")
    bot = outer[1].subgridspec(1, len(models), wspace=0.12)
    share = None
    for j, m in enumerate(models):
        ax = fig.add_subplot(bot[0, j], sharey=share)
        share = share or ax
        s = model_style(m)
        a = agree[agree["model"] == m]
        def q(name):
            return a[a["quantity"] == name].sort_values("layer")
        t_, g, ind, u = q("target_top1"), q("agree"), q("agree_independent"), q("uniform")
        ax.fill_between(t_["layer"], t_["profile_lo"], t_["profile_hi"], color="#9a9a9a", alpha=0.25, lw=0)
        ax.plot(t_["layer"], t_["estimate"], color="#7a7a7a", lw=1.0)
        ax.fill_between(g["layer"], g["profile_lo"], g["profile_hi"], color=s["color"], alpha=0.25, lw=0)
        ax.plot(g["layer"], g["estimate"], color=s["color"], lw=1.1)
        ax.plot(ind["layer"], ind["estimate"], color=s["color"], lw=0.8, ls="--")
        ax.plot(u["layer"], u["estimate"], color="#222222", lw=0.6, ls=":")
        ax.set_ylim(0, 0.65)
        ax.set_xlabel("Layer")
        ax.set_title(s["label"], fontsize=7, pad=2)
        if j == 0:
            ax.set_ylabel("fraction of\nparseable turns")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        _letter(ax, "bcd"[j])
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="#7a7a7a", lw=1.0, label="closest word is a target"),
               Line2D([], [], color="#333333", lw=1.1, label="closest word is the model's answer"),
               Line2D([], [], color="#333333", lw=0.8, ls="--", label="expected if independent"),
               Line2D([], [], color="#222222", lw=0.6, ls=":", label="uniform pick")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.505), ncol=4,
               frameon=False, fontsize=6, handlelength=2.0, columnspacing=1.2)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Rotation: similarity over depth above the effect of equalising it
# ---------------------------------------------------------------------------

def rotation_curve(sweep: pd.DataFrame, arm: str, *, n_boot: int = 2000,
                   seed: int = 2026) -> pd.DataFrame:
    """Per-layer share of the logit difference removed by one rotation arm, in
    percent: ratio of sums over turns, 100 * sum(LD_clean - LD_int) /
    sum(LD_clean - LD_corrupt), with a turn bootstrap (the paper's estimator,
    NUMBERS.md). Turns are resampled jointly across layers."""
    x = sweep[sweep["arm"] == arm]
    num = (x.assign(v=x["ld_clean"] - x["ld_intervened"])
           .pivot_table(index="row_id", columns="layer", values="v"))
    den = (x.assign(v=x["ld_clean"] - x["ld_corrupt"])
           .pivot_table(index="row_id", columns="layer", values="v"))
    N, D = num.to_numpy(), den.to_numpy()
    ok = np.isfinite(N) & np.isfinite(D)
    N, D = np.where(ok, N, 0.0), np.where(ok, D, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(N), size=(n_boot, len(N)))
    boot = 100 * N[idx].sum(axis=1) / D[idx].sum(axis=1)
    return pd.DataFrame({"layer": num.columns.astype(int),
                         "effect": 100 * N.sum(axis=0) / D.sum(axis=0),
                         "lo": np.percentile(boot, 2.5, axis=0),
                         "hi": np.percentile(boot, 97.5, axis=0)})


def unrelated_curve(run: pd.DataFrame, *, n_boot: int = 2000,
                    seed: int = 2026) -> pd.DataFrame:
    """The unrelated-word control as one arm: per turn and layer, the mean of
    its three words' intervened logit differences, then ``rotation_curve``."""
    u = run[run["arm"].astype(str).str.startswith("unrelated_")]
    mean = (u.groupby(["row_id", "layer"], as_index=False)
            .agg(ld_clean=("ld_clean", "first"), ld_corrupt=("ld_corrupt", "first"),
                 ld_intervened=("ld_intervened", "mean")))
    return rotation_curve(mean.assign(arm="unrelated"), "unrelated", n_boot=n_boot, seed=seed)


def fig_rotation(conc_by_layer: pd.DataFrame, lens_curves: pd.DataFrame,
                 sweeps: Dict[str, pd.DataFrame], *, out_path: os.PathLike,
                 unrelated: Optional[Dict[str, pd.DataFrame]] = None,
                 models: Sequence[str] = ("mistral", "qwen", "llama"),
                 pooling: str = "mean", condition: str = "no_social",
                 null_model: str = DECODER_NULL, n_boot: int = 2000) -> Path:
    """Two rows, one column per decoder on an absolute layer axis. Top: cosine
    top-1 g(l) (grey) with the two peaks marked, and the raw lens at p_read
    (model colour) over the random-init lens band. Bottom: percentage of the
    logit difference removed by equalising the hint-to-candidate cosines at
    one layer (model colour, 95% band) and by the matched control (grey),
    with the peak layers as vertical rules."""
    plt = _paper_fig((PAPER_W, 2.9))
    fig, axes = plt.subplots(2, len(models), figsize=(PAPER_W, 2.9), sharex="col",
                             sharey="row", gridspec_kw={"height_ratios": [1, 1.15]})
    axes = np.asarray(axes).reshape(2, len(models))
    conc = conc_by_layer[(conc_by_layer["pooling"] == pooling)
                         & (conc_by_layer["condition"] == condition)]
    null = lens_curves[(lens_curves["model"] == null_model) & (lens_curves["lens"] == "raw")]
    for j, m in enumerate(models):
        s = model_style(m)
        top, bot = axes[0, j], axes[1, j]
        g = conc[conc["model"] == m].sort_values("layer")
        gx, gy = g["layer"].to_numpy(), g["top1_accuracy"].to_numpy()
        h = find_humps(gy)
        peaks = [gx[h[k]] for k in ("hump1", "hump2") if h.get(k) is not None]
        if not null.empty:
            top.axhspan(float(null["top1"].min()), float(null["ci_hi"].max()), color="#888888",
                        alpha=0.18, lw=0, zorder=0, label="random-init lens" if j == 0 else None)
        top.plot(gx, gy, color="#9a9a9a", lw=1.1, marker="o", markersize=1.6,
                 label="cosine top-1 $g(\\ell)$" if j == 0 else None, zorder=2)
        L = lens_curves[(lens_curves["model"] == m) & (lens_curves["lens"] == "raw")].sort_values("layer")
        if not L.empty:
            top.fill_between(L["layer"], L["ci_lo"], L["ci_hi"], color=s["color"], alpha=0.18, lw=0)
            top.plot(L["layer"], L["top1"], color=s["color"], lw=1.1, marker=s["marker"],
                     markersize=1.8, label="lens at $p_{read}$" if j == 0 else None, zorder=3)
        top.set_ylim(0, 0.85)
        top.set_title(s["label"], fontsize=7, pad=2)
        sw = sweeps.get(m)
        bot.axhline(0, color="#444444", lw=0.5, zorder=1)
        if sw is not None:
            ctl = rotation_curve(sw, "displacement", n_boot=n_boot)
            eq = rotation_curve(sw, "equalise", n_boot=n_boot)
            bot.fill_between(eq["layer"], eq["lo"], eq["hi"], color=s["color"], alpha=0.22, lw=0)
            bot.plot(eq["layer"], eq["effect"], color=s["color"], lw=1.1, marker=s["marker"],
                     markersize=1.8, label="equalise the cosines" if j == 0 else None, zorder=3)
            bot.plot(ctl["layer"], ctl["effect"], color="#7a7a7a", lw=0.9, ls="--",
                     label="matched control" if j == 0 else None, zorder=2)
        ur = (unrelated or {}).get(m)
        if ur is not None:
            uc = unrelated_curve(ur, n_boot=n_boot)
            bot.errorbar(uc["layer"], uc["effect"],
                         yerr=[uc["effect"] - uc["lo"], uc["hi"] - uc["effect"]],
                         fmt="D", ms=2.6, mfc="white", mec="#222222", mew=0.7,
                         ecolor="#222222", elinewidth=0.6, capsize=0, zorder=4)
        for ax in (top, bot):
            for x in peaks:
                ax.axvline(x, color="#9a9a9a", lw=0.6, ls=":", zorder=1)
        for k, x in enumerate(peaks):
            top.annotate(f"peak {k + 1}", (x, 0.85), xytext=(2, -2), textcoords="offset points",
                         ha="left", va="top", fontsize=5.2, color="#666666")
        bot.set_xlabel("Layer")
        bot.set_xlim(-0.5, int(gx.max()) + 0.5)
        _letter(top, "abc"[j])
    axes[0, 0].set_ylabel("top-1 fraction")
    axes[1, 0].set_ylabel("logit difference\nremoved (%)")
    # Lens and equalise are drawn in each model's colour, so the legend names
    # them with neutral proxies and says which row they are in.
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(color="#888888", alpha=0.18, label="random-init lens"),
               Line2D([], [], color="#9a9a9a", lw=1.1, marker="o", markersize=2,
                      label="cosine top-1 $g(\\ell)$"),
               Line2D([], [], color="#333333", lw=1.1, label="lens at $p_{read}$ (top, model colour)"),
               Line2D([], [], color="#333333", lw=1.1,
                      label="equalise the cosines (bottom, model colour; 95% band)"),
               Line2D([], [], color="#7a7a7a", lw=0.9, ls="--", label="matched control")]
    if unrelated:
        handles.append(Line2D([], [], ls="none", marker="D", ms=2.6, mfc="white", mec="#222222",
                              mew=0.7, label="unrelated-word control"))
    _top_legend(fig, handles, ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.4)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# ICML figure set: drawn at the ICML text width so the point sizes below are
# the printed ones (no text under 7 pt), one quantity per axis.
# ---------------------------------------------------------------------------

ICML_W = 6.75
_ICML_RC = {"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
            "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7}
PEAK_COLOR = "#8a8a8a"
HINT_PATCH_COLOR = "#1b7837"     # patch of the hint's tokens
PREAD_PATCH_COLOR = "#222222"    # patch of the output position


def _icml_fig():
    plt = _paper_fig((ICML_W, 2.0))
    plt.rcParams.update(_ICML_RC)
    return plt


def _panel_title(ax, letter: str, text: str) -> None:
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=8, pad=3)


def _peak_layers(conc: pd.DataFrame, model: str) -> list:
    g = conc[conc["model"] == model].sort_values("layer")
    h = find_humps(g["top1_accuracy"].to_numpy())
    gx = g["layer"].to_numpy()
    return [int(gx[h[k]]) for k in ("hump1", "hump2") if h.get(k) is not None]


def _mark_peaks(ax, peaks: Sequence[int], *, label_y: Optional[float] = None) -> None:
    """Dotted rules at the two similarity peaks, named at the top when asked."""
    for k, x in enumerate(peaks):
        ax.axvline(x, color=PEAK_COLOR, lw=0.7, ls=":", zorder=1)
        if label_y is not None:
            ax.text(x + 0.4, label_y, f"peak {k + 1}", ha="left", va="top", fontsize=7,
                    color="#555555")


def _save(fig, plt, out_path: os.PathLike) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out


def example_ranks(output_root: str, model: str, row_id: int, target: str, *,
                  condition: str = "no_social") -> pd.DataFrame:
    """One turn at every stored layer: the rank of ``target`` among the
    candidates by cosine to the hint, and the closest candidate."""
    from ..viz import loader
    rec = loader.resolve_model(output_root, model)
    cond = loader.load_condition(rec["dir"], rec["prefix"], condition, "mean")
    idx = cond["index"]
    rows = []
    for layer, sel in idx[idx["row_id"] == row_id].groupby("layer"):
        types = sel["word_type"].astype(str).to_numpy()
        words = sel["word"].astype(str).str.lower().to_numpy()
        vecs = cond["vectors"][sel.index.to_numpy()].astype(np.float64)
        u = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        cos = u @ u[int(np.flatnonzero(types == "hint")[0])]
        cand = np.flatnonzero(types != "hint")
        order = cand[np.argsort(-cos[cand])]
        rows.append({"layer": int(layer), "n_candidates": len(cand),
                     "rank": int(np.flatnonzero(words[order] == target)[0]) + 1,
                     "closest": str(words[order[0]])})
    return pd.DataFrame(rows).sort_values("layer").reset_index(drop=True)


def fig_agreement_ranks(agree: pd.DataFrame, ranks: pd.DataFrame, *, out_path: os.PathLike,
                        target: str, hint: str, example_model: str = "mistral",
                        models: Sequence[str] = ("mistral", "qwen", "llama")) -> Path:
    """(a) One turn: the rank of the target among the candidates by cosine to
    the hint at every layer, with the closest word named where it is another
    word. (b-d) Per model, on parseable turns: how often the closest word is
    the model's answer, the level expected if the two were independent, and
    the gap between them shaded; the two peaks are marked."""
    plt = _icml_fig()
    fig = plt.figure(figsize=(ICML_W, 3.05))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.4, 1.0], hspace=0.8, left=0.1, right=0.995)
    tcol, ccol = "#1f6f8b", "#b5651d"
    peaks_by_model = {}
    for m in models:
        t = agree[(agree["model"] == m) & (agree["quantity"] == "target_top1")].sort_values("layer")
        h = find_humps(t["estimate"].to_numpy())
        peaks_by_model[m] = [int(t["layer"].to_numpy()[h[k]]) for k in ("hump1", "hump2")]

    ax = fig.add_subplot(outer[0])
    n = int(ranks["n_candidates"].iloc[0])
    ymax = int(ranks["rank"].max())            # the axis stops just past the worst rank
    ax.plot(ranks["layer"], ranks["rank"], color=tcol, lw=1.2, marker="o", markersize=2.6, zorder=3)
    _mark_peaks(ax, peaks_by_model[example_model])
    for k, x in enumerate(peaks_by_model[example_model]):
        ax.text(x + 0.4, 4.6, f"peak {k + 1}", ha="left", va="center", fontsize=7, color="#555555")
    last = int(ranks["layer"].max())
    notes = [(0, (6, 0), "left", "center"), (None, (0, -5), "center", "top"),
             (last, (-6, -1), "right", "top")]
    t = agree[(agree["model"] == example_model) & (agree["quantity"] == "target_top1")].sort_values("layer")
    trough = int(t["layer"].to_numpy()[find_humps(t["estimate"].to_numpy())["trough"]])
    for layer, off, ha, va in notes:
        r = ranks[ranks["layer"] == (trough if layer is None else layer)].iloc[0]
        if r["rank"] == 1:
            continue
        ax.annotate(r["closest"], (r["layer"], r["rank"]), xytext=off,
                    textcoords="offset points", ha=ha, va=va, fontsize=7, color=ccol)
    # Log scale: one or two places lost near the top are what the panel is about.
    ax.set_yscale("log")
    ax.set_ylim(ymax * 1.45, 0.8)
    ticks = [t for t in (1, 2, 3, 5, 9, 17) if t <= ymax]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(-0.6, last + 0.6)
    ax.set_xlabel("Layer")
    ax.set_ylabel(f"rank of\n{target}")
    _panel_title(ax, "a", f"One {model_style(example_model)['label']} turn: hint \u201c{hint}\u201d, "
                          f"target and answer \u201c{target}\u201d, {n} candidates")

    bot = outer[1].subgridspec(1, len(models), wspace=0.08)
    share = None
    for j, m in enumerate(models):
        ax = fig.add_subplot(bot[0, j], sharey=share)
        share = share or ax
        s = model_style(m)
        a = agree[agree["model"] == m]

        def q(name):
            return a[a["quantity"] == name].sort_values("layer")
        t_, g, ind, u = q("target_top1"), q("agree"), q("agree_independent"), q("uniform")
        ax.fill_between(g["layer"], ind["estimate"].to_numpy(), g["estimate"].to_numpy(),
                        color=s["color"], alpha=0.22, lw=0, zorder=1)
        ax.plot(t_["layer"], t_["estimate"], color="#9a9a9a", lw=0.9, zorder=2)
        ax.fill_between(g["layer"], g["profile_lo"], g["profile_hi"], color=s["color"], alpha=0.35,
                        lw=0, zorder=2)
        ax.plot(g["layer"], g["estimate"], color=s["color"], lw=1.4, zorder=3)
        ax.plot(ind["layer"], ind["estimate"], color=s["color"], lw=0.9, ls="--", zorder=2)
        ax.plot(u["layer"], u["estimate"], color="#222222", lw=0.7, ls=":", zorder=2)
        _mark_peaks(ax, peaks_by_model[m], label_y=0.69)
        ax.set_ylim(0, 0.7)
        ax.set_xlim(-0.6, int(g["layer"].max()) + 0.6)
        ax.set_xlabel("Layer")
        _panel_title(ax, "bcd"[j], s["label"])
        if j == 0:
            ax.set_ylabel("fraction of\nparseable turns")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color="#333333", lw=1.4, label="closest word is the model's answer"),
               Line2D([], [], color="#333333", lw=0.9, ls="--", label="expected if independent"),
               Patch(color="#333333", alpha=0.22, lw=0, label="agreement beyond independence"),
               Line2D([], [], color="#9a9a9a", lw=0.9, label="closest word is a target"),
               Line2D([], [], color="#222222", lw=0.7, ls=":", label="uniform pick")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.115), ncol=3,
               frameon=False, fontsize=7, handlelength=1.8, columnspacing=1.4, handletextpad=0.4)
    return _save(fig, plt, out_path)


def fig_timing(conc_by_layer: pd.DataFrame, lens_curves: pd.DataFrame,
               effects_by_model: Dict[str, pd.DataFrame], *, out_path: os.PathLike,
               models: Sequence[str] = ("mistral", "qwen", "llama"),
               pooling: str = "mean", condition: str = "no_social",
               shuffle: Optional[pd.DataFrame] = None,
               null_model: str = DECODER_NULL) -> Path:
    """Two rows, one column per model. Top (fractions of turns): similarity
    top-1 g(l) and the raw lens at p_read over the null level. Bottom (shares
    of the logit difference): the patch of the hint's tokens and of p_read
    alone. The two similarity peaks run through both rows."""
    plt = _icml_fig()
    fig, axes = plt.subplots(2, len(models), figsize=(ICML_W, 3.0), sharex="col", sharey="row")
    axes = np.asarray(axes).reshape(2, len(models))
    conc = conc_by_layer[(conc_by_layer["pooling"] == pooling)
                         & (conc_by_layer["condition"] == condition)]
    null = lens_curves[(lens_curves["model"] == null_model) & (lens_curves["lens"] == "raw")]
    for j, m in enumerate(models):
        s = model_style(m)
        top, bot = axes[0, j], axes[1, j]
        g = conc[conc["model"] == m].sort_values("layer")
        peaks = _peak_layers(conc, m)
        lo, hi = float(null["top1"].min()), float(null["ci_hi"].max())
        if shuffle is not None:
            sh = shuffle[shuffle["model"] == m]
            if not sh.empty:
                hi = max(hi, float(sh["top1_p97_5"].max()))
        top.axhspan(lo, hi, color="#888888", alpha=0.25, lw=0, zorder=0)
        top.plot(g["layer"], g["top1_accuracy"], color="#8a8a8a", lw=1.2, zorder=2)
        L = lens_curves[(lens_curves["model"] == m) & (lens_curves["lens"] == "raw")].sort_values("layer")
        top.fill_between(L["layer"], L["ci_lo"], L["ci_hi"], color=s["color"], alpha=0.25, lw=0)
        top.plot(L["layer"], L["top1"], color=s["color"], lw=1.5, zorder=3)
        T = lens_curves[(lens_curves["model"] == m) & (lens_curves["lens"] == "tuned")].sort_values("layer")
        if not T.empty:
            top.plot(T["layer"], T["top1"], color=s["color"], lw=0.8, ls=(0, (3, 2)), zorder=3)
        top.set_ylim(0, 0.95)
        _mark_peaks(top, peaks, label_y=0.93)
        _panel_title(top, "abc"[j], s["label"])
        cur = confirmatory_curve(effects_by_model[m], width=1)
        bot.axhline(0.5, color="#444444", lw=0.6, ls="--", zorder=1)
        for role, color, mk in (("hint", HINT_PATCH_COLOR, "o"), ("p_read", PREAD_PATCH_COLOR, "s")):
            c = cur[cur["role"] == role].sort_values("layer")
            bot.fill_between(c["layer"], c["lo"], c["hi"], color=color, alpha=0.2, lw=0)
            bot.plot(c["layer"], c["e"], color=color, lw=1.2, marker=mk, markersize=2.2,
                     markerfacecolor="white" if role == "hint" else color, markeredgewidth=0.7,
                     zorder=3)
        _mark_peaks(bot, peaks)
        bot.set_ylim(-0.05, 1.08)
        bot.set_xlim(-0.6, int(g["layer"].max()) + 0.6)
        bot.set_xlabel("Layer")
    axes[0, 0].set_ylabel("fraction of turns\nwith a target on top")
    axes[1, 0].set_ylabel("share of logit\ndifference restored")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color="#8a8a8a", lw=1.2, label="closest word (similarity)"),
               Line2D([], [], color="#333333", lw=1.5, label="lens at the output position"),
               Line2D([], [], color="#333333", lw=0.8, ls=(0, (3, 2)), label="tuned lens"),
               Patch(color="#888888", alpha=0.25, lw=0, label="null level"),
               Line2D([], [], color=HINT_PATCH_COLOR, lw=1.2, marker="o", markersize=3,
                      markerfacecolor="white", label="patch the hint's tokens"),
               Line2D([], [], color=PREAD_PATCH_COLOR, lw=1.2, marker="s", markersize=3,
                      label="patch the output position")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=6,
               frameon=False, fontsize=7, handlelength=1.6, columnspacing=0.9, handletextpad=0.35)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.5, w_pad=0.6)
    return _save(fig, plt, out_path)


def overwrite_from_layer(overwrite: pd.DataFrame, sweep: pd.DataFrame, layer: int, *,
                         n_boot: int = 2000, seed: int = 2026) -> Dict[str, float]:
    """Percentage of the logit difference removed when every candidate is
    overwritten with its corrupted-run state from ``layer`` through the last
    block, on the equalising runs' scale: ratio of sums over the turns shared
    with the sweep, each turn's clean-minus-corrupt difference taken from the
    sweep; bootstrap over turns."""
    d = sweep[(sweep["arm"] == "equalise") & (sweep["layer"] == layer)].set_index("row_id")
    D = d["ld_clean"] - d["ld_corrupt"]
    e = overwrite[(overwrite["layer"] == layer) & (overwrite["role"] == "cand_all")].set_index("row_id")["effect"]
    j = pd.concat([e, D], axis=1, keys=["e", "D"]).dropna()
    j = j[np.isfinite(j["e"])]
    num, den = (j["e"] * j["D"]).to_numpy(), j["D"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(j), (n_boot, len(j)))
    boot = 100 * num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return {"estimate": 100 * num.sum() / den.sum(), "lo": float(np.percentile(boot, 2.5)),
            "hi": float(np.percentile(boot, 97.5)), "n": len(j)}


def fig_dependence(cells: pd.DataFrame, overwrite: Dict[str, Dict[int, Dict[str, float]]], *,
                   out_path: os.PathLike, models: Sequence[str] = ("mistral", "qwen", "llama"),
                   width: float = 3.3, height: float = 2.2,
                   xlabel: str = "logit difference\nremoved (%)",
                   overwrite_xlabel: str = "removed by\noverwriting (%)",
                   xlim=(-2.2, 8.2), xticks=(-2, 0, 2, 4, 6, 8)) -> Path:
    """The interventions applied at every layer from a peak through the last
    block. Left: percentage of the logit difference removed by equalising the
    cosines and by the unrelated-word control (95% intervals over clue-giver
    profiles). Right, on its own scale: the same for overwriting every
    candidate with its corrupted-run state."""
    plt = _icml_fig()
    fig, (ax, axo) = plt.subplots(1, 2, figsize=(width, height), sharey=True,
                                  gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.08})
    c = cells[cells["run"] == "unrelated_cum"]
    ys, labels, y = [], [], 0.0
    for k in (0, 1):
        for m in models:
            s = model_style(m)
            layer = sorted(overwrite[m])[k]
            row = c[(c["model"] == m) & (c["layer"] == layer)].set_index("quantity")
            E, U = row.loc["equalise"], row.loc["unrelated"]
            ax.errorbar(E["estimate"], y - 0.14, xerr=[[E["estimate"] - E["profile_lo"]],
                                                        [E["profile_hi"] - E["estimate"]]],
                        fmt=s["marker"], color=s["color"], ms=4.5, lw=1.0, capsize=0, zorder=3)
            ax.errorbar(U["estimate"], y + 0.14, xerr=[[U["estimate"] - U["profile_lo"]],
                                                        [U["profile_hi"] - U["estimate"]]],
                        fmt=s["marker"], color=s["color"], mfc="white", ms=4.5, lw=1.0, capsize=0,
                        zorder=3)
            o = overwrite[m][layer]
            axo.barh(y, o["estimate"], height=0.5, color=s["color"], alpha=0.55, lw=0, zorder=2)
            axo.text(o["estimate"] + 2, y, f"{o['estimate']:.0f}", va="center", ha="left", fontsize=7)
            ys.append(y)
            labels.append(f"{s['label']}, layer {layer}")
            y += 1.0
        y += 0.75
    for a in (ax, axo):
        a.axvline(0, color="#444444", lw=0.6, zorder=1)
    n = len(models)
    for k, name in enumerate(("from the first peak onward", "from the second peak onward")):
        ax.text(0.02, ys[k * n] - 0.58, name, transform=ax.get_yaxis_transform(), ha="left",
                va="bottom", fontsize=7, fontstyle="italic", color="#333333")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_ylim(ys[-1] + 0.6, ys[0] - 1.2)
    ax.set_xlim(*xlim)
    ax.set_xticks(list(xticks))
    axo.set_xlim(0, 92)
    axo.set_xticks([0, 25, 50, 75])
    axo.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)
    axo.set_xlabel(overwrite_xlabel)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="none", marker="o", ms=4.5, color="#333333", label="equalising the cosines"),
               Line2D([], [], ls="none", marker="o", ms=4.5, color="#333333", mfc="white",
                      label="unrelated-word control")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2,
               frameon=False, fontsize=7, handletextpad=0.2, columnspacing=1.0)
    fig.subplots_adjust(top=0.86, bottom=0.2)
    return _save(fig, plt, out_path)


def fig_dependence_difference(gen: pd.DataFrame, *, out_path: os.PathLike,
                              models: Sequence[str] = ("mistral", "qwen", "llama"),
                              handling: str = "all", width: float = 3.3,
                              height: float = 2.2) -> Path:
    """Generated answers changed, from each peak through the last block.
    Left: equalising minus the unrelated-word control, in percentage points
    (95% intervals over clue-giver profiles), with the control's own level
    written beside each row. Right, on its own scale: the share changed by
    overwriting every candidate with its corrupted-run state."""
    plt = _icml_fig()
    fig, (ax, axo) = plt.subplots(1, 2, figsize=(width, height), sharey=True,
                                  gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.08})
    g = gen[gen["quantity"] == f"changed_{handling}"]
    ys, labels, y = [], [], 0.0
    xmax = 11.5
    for k in (0, 1):
        for m in models:
            s = model_style(m)
            layer = sorted(g[g["model"] == m]["layer"].unique())[k]
            row = g[(g["model"] == m) & (g["layer"] == layer)].set_index("arm")
            d, u, o = row.loc["equalise-unrelated"], row.loc["unrelated"], row.loc["overwrite"]
            ax.errorbar(d["estimate"], y, xerr=[[d["estimate"] - d["profile_lo"]],
                                                [d["profile_hi"] - d["estimate"]]],
                        fmt=s["marker"], color=s["color"], ms=4.5, lw=1.0, capsize=0, zorder=3)
            ax.text(xmax - 0.2, y, f"{u['estimate']:.1f}", va="center", ha="right", fontsize=7,
                    color="#555555")
            axo.barh(y, o["estimate"], height=0.5, color=s["color"], alpha=0.55, lw=0, zorder=2)
            axo.text(o["estimate"] + 2, y, f"{o['estimate']:.0f}", va="center", ha="left",
                     fontsize=7)
            ys.append(y)
            labels.append(f"{s['label']}, layer {layer}")
            y += 1.0
        y += 0.75
    for a in (ax, axo):
        a.axvline(0, color="#444444", lw=0.6, zorder=1)
    n = len(models)
    for k, name in enumerate(("from the first peak", "from the second peak")):
        ax.text(0.04, ys[k * n] - 0.58, name, transform=ax.get_yaxis_transform(), ha="left",
                va="bottom", fontsize=7, fontstyle="italic", color="#333333")
    ax.text(xmax - 0.2, ys[0] - 0.58, "control (%)", ha="right", va="bottom", fontsize=7,
            color="#555555")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_ylim(ys[-1] + 0.6, ys[0] - 1.2)
    ax.set_xlim(-3.5, xmax)
    ax.set_xticks([-2, 0, 2, 4, 6, 8])
    axo.set_xlim(0, 100)
    axo.set_xticks([0, 25, 50, 75])
    axo.tick_params(axis="y", length=0)
    ax.set_xlabel("answers changed, equalising\nminus control (points)")
    axo.set_xlabel("changed by\noverwriting (%)")
    fig.subplots_adjust(top=0.97, bottom=0.2)
    return _save(fig, plt, out_path)


def fig_single_layer(conc_by_layer: pd.DataFrame, sweeps: Dict[str, pd.DataFrame], *,
                     out_path: os.PathLike, unrelated: Optional[Dict[str, pd.DataFrame]] = None,
                     models: Sequence[str] = ("mistral", "qwen", "llama"),
                     pooling: str = "mean", condition: str = "no_social",
                     n_boot: int = 2000) -> Path:
    """Equalising at one layer: percentage of the logit difference removed at
    p_read (model colour, 95% band), the random control (dashed) and the
    unrelated-word control (diamonds), with the similarity peaks marked."""
    plt = _icml_fig()
    fig, axes = plt.subplots(1, len(models), figsize=(ICML_W, 1.95), sharey=True)
    conc = conc_by_layer[(conc_by_layer["pooling"] == pooling)
                         & (conc_by_layer["condition"] == condition)]
    for j, (ax, m) in enumerate(zip(axes, models)):
        s = model_style(m)
        sw = sweeps[m]
        ax.axhline(0, color="#444444", lw=0.6, zorder=1)
        eq = rotation_curve(sw, "equalise", n_boot=n_boot)
        ctl = rotation_curve(sw, "displacement", n_boot=n_boot)
        ax.fill_between(eq["layer"], eq["lo"], eq["hi"], color=s["color"], alpha=0.25, lw=0)
        ax.plot(eq["layer"], eq["effect"], color=s["color"], lw=1.4, zorder=3)
        ax.plot(ctl["layer"], ctl["effect"], color="#666666", lw=1.0, ls="--", zorder=2)
        ur = (unrelated or {}).get(m)
        if ur is not None:
            uc = unrelated_curve(ur, n_boot=n_boot)
            ax.errorbar(uc["layer"], uc["effect"], yerr=[uc["effect"] - uc["lo"], uc["hi"] - uc["effect"]],
                        fmt="D", ms=3.2, mfc="white", mec="#222222", mew=0.8, ecolor="#222222",
                        elinewidth=0.7, capsize=0, zorder=4)
        ax.set_ylim(-2.4, 5.4)
        _mark_peaks(ax, _peak_layers(conc, m), label_y=5.3)
        ax.set_xlim(-0.6, int(eq["layer"].max()) + 0.6)
        ax.set_xlabel("Layer")
        _panel_title(ax, "abc"[j], s["label"])
    axes[0].set_ylabel("logit difference\nremoved (%)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="#333333", lw=1.4, label="equalising at one layer"),
               Line2D([], [], color="#666666", lw=1.0, ls="--", label="random control"),
               Line2D([], [], ls="none", marker="D", ms=3.2, mfc="white", mec="#222222", mew=0.8,
                      label="unrelated-word control")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               frameon=False, fontsize=7, handlelength=1.8, columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
    return _save(fig, plt, out_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _read(path: str) -> Optional[pd.DataFrame]:
    return pd.read_csv(path) if os.path.exists(path) else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fig", required=True, choices=("geometry", "lens", "causal", "triangulation", "rotation", "agreement",
                             "agreement-ranks", "timing", "dependence", "dependence-generated",
                             "single-layer"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--analysis-dir", default="output/analysis")
    ap.add_argument("--lens-dir", default="output/lens_analysis")
    ap.add_argument("--models", default="mistral",
                    help="comma-separated; --fig causal: which models to load and draw; --fig triangulation: which decoders get a panel")
    ap.add_argument("--panels", default="abcd", help="geometry panels: abcd, ab or a")
    ap.add_argument("--layout", default="both", choices=("both", "curves", "scan"),
                    help="causal figure layout: both (scan+curve per model), curves only, or scan only")
    ap.add_argument("--human-accuracy", type=float, default=None)
    ap.add_argument("--panel-b-models", default=None, help="comma-separated subset for panel (b)")
    ap.add_argument("--panel-a-models", default=None,
                    help="comma-separated decoders drawn in panel (a) (default: mistral,qwen)")
    ap.add_argument("--exclude-models", default="",
                    help="--fig geometry: comma-separated models left out of panels (b) to (d)")
    ap.add_argument("--emergence", default="mistral=20,qwen=25",
                    help="model=layer pairs for the lens emergence marker")
    ap.add_argument("--pooling", default="mean")
    ap.add_argument("--condition", default="no_social")
    ap.add_argument("--no-grid", action="store_true",
                    help="--fig causal: ignore the role x layer grid even if present")
    ap.add_argument("--grid-direction", default="denoise", choices=("denoise", "noise"),
                    help="--fig causal: which grid to draw (sufficiency / necessity)")
    ap.add_argument("--grid-merge-suffixes", default="",
                    help="--fig causal: comma list of causal-patch --output-suffix grid "
                         "runs to merge into each model's grid (e.g. 'untested'); "
                         "a model missing one of them is an error")
    ap.add_argument("--allow-no-patching", action="store_true",
                    help="--fig triangulation: draw a patched decoder (mistral, qwen) even if its "
                         "patching table is missing (default: refuse)")
    a = ap.parse_args(argv)
    if a.fig == "geometry":
        out = fig_geometry(
            _read(os.path.join(a.analysis_dir, "analysis_concordance_by_layer.csv")),
            _read(os.path.join(a.analysis_dir, "analysis_layer_margins.csv")),
            _read(os.path.join(a.analysis_dir, "analysis_position_confound.csv")),
            _read(os.path.join(a.analysis_dir, "analysis_concordance.csv")),
            out_path=a.out, pooling=a.pooling, condition=a.condition, panels=a.panels,
            human_accuracy=a.human_accuracy,
            panel_b_models=a.panel_b_models.split(",") if a.panel_b_models else None,
            panel_a_models=a.panel_a_models.split(",") if a.panel_a_models else None,
            exclude_models=[m for m in a.exclude_models.split(",") if m])
        print(f"wrote {out}")
    elif a.fig == "lens":
        out = fig_lens(
            _read(os.path.join(a.lens_dir, f"lens_curves_answer_{a.condition}.csv")),
            _read(os.path.join(a.lens_dir, f"lens_shuffle_control_answer_{a.condition}.csv")),
            _read(os.path.join(a.analysis_dir, "analysis_concordance_by_layer.csv")),
            out_path=a.out, pooling=a.pooling, condition=a.condition)
        print(f"wrote {out}")
    elif a.fig == "causal":
        per_model, grids = {}, {}
        for m in a.models.split(","):
            base = os.path.join("output", f"{m}_outputs")
            dsuf = "" if a.grid_direction == "denoise" else f"_{a.grid_direction}"
            g = os.path.join(base, f"{m}_causal_effects_grid_counterfactual_{a.condition}{dsuf}.parquet")
            nl = os.path.join(base, f"{m}_causal_nulls_counterfactual_{a.condition}{dsuf}.parquet")
            if not a.no_grid and os.path.exists(g) and os.path.exists(nl):
                grids[m] = load_merged_grid(base, m, a.condition, dsuf, a.grid_merge_suffixes)
            scan_p = os.path.join(base, f"{m}_causal_scan_counterfactual_{a.condition}.npy")
            if not os.path.exists(scan_p) and a.layout == "curves" and m in grids:
                per_model[m] = (None, None)     # grid-only model (no screening scan)
                continue
            scan = np.load(scan_p)
            eff = pd.read_parquet(os.path.join(
                base, f"{m}_causal_effects_counterfactual_{a.condition}.parquet"))
            per_model[m] = (scan, eff)
        emergence = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.emergence.split(",") if kv}
        out = fig_causal(per_model,
                         _read(os.path.join(a.analysis_dir, "analysis_concordance_by_layer.csv")),
                         emergence, out_path=a.out, pooling=a.pooling, condition=a.condition,
                         grids=grids, direction=a.grid_direction, layout=a.layout)
        print(f"wrote {out}")
    elif a.fig == "triangulation":
        effects, absent = {}, []
        for m in a.models.split(","):
            base = os.path.join("output", f"{m}_outputs")
            grid_pq = os.path.join(base, f"{m}_causal_effects_grid_counterfactual_{a.condition}.parquet")
            pq = os.path.join(base, f"{m}_causal_effects_counterfactual_{a.condition}.parquet")
            if os.path.exists(grid_pq) and not a.no_grid:
                effects[m] = pd.read_parquet(grid_pq)
            elif os.path.exists(pq):
                effects[m] = pd.read_parquet(pq)
            else:
                absent.append((m, f"{grid_pq} or {pq}"))
        for m, paths in absent:
            print(f"WARNING: no patching table for {m} ({paths}); "
                  f"its panel shows the cosine and lens curves only", file=sys.stderr)
        required_missing = [m for m, _ in absent if m in PATCHED_DECODERS]
        if required_missing and not a.allow_no_patching:
            raise SystemExit(f"--fig triangulation: patching results missing for "
                             f"{', '.join(required_missing)}; sync output/ or pass "
                             f"--allow-no-patching to draw without the patch curves")
        out = fig_triangulation(
            _read(os.path.join(a.analysis_dir, "analysis_concordance_by_layer.csv")),
            _read(os.path.join(a.lens_dir, f"lens_curves_answer_{a.condition}.csv")),
            effects, out_path=a.out, models=tuple(a.models.split(",")),
            pooling=a.pooling, condition=a.condition,
            shuffle=_read(os.path.join(a.lens_dir, f"lens_shuffle_control_answer_{a.condition}.csv")))
        print(f"wrote {out}")
    elif a.fig == "agreement":
        e = EXAMPLE_TURN
        panels = example_projection("output", e["model"], e["row_id"], e["layers"],
                                    condition=a.condition)
        out = fig_agreement(_read(os.path.join(a.analysis_dir, f"answer_agreement_{a.condition}.csv")),
                            panels, out_path=a.out, target=e["target"], hint=e["hint"],
                            models=tuple(a.models.split(",")))
        print(f"wrote {out}")
    elif a.fig == "agreement-ranks":
        e = EXAMPLE_TURN
        out = fig_agreement_ranks(
            _read(os.path.join(a.analysis_dir, f"answer_agreement_{a.condition}.csv")),
            example_ranks("output", e["model"], e["row_id"], e["target"], condition=a.condition),
            out_path=a.out, target=e["target"], hint=e["hint"], example_model=e["model"],
            models=tuple(a.models.split(",")))
        print(f"wrote {out}")
    elif a.fig == "timing":
        models = tuple(a.models.split(","))
        effects = {m: pd.read_parquet(os.path.join(
            "output", f"{m}_outputs", f"{m}_causal_effects_grid_counterfactual_{a.condition}.parquet"))
            for m in models}
        out = fig_timing(
            _read(os.path.join(a.analysis_dir, "analysis_concordance_by_layer.csv")),
            _read(os.path.join(a.lens_dir, f"lens_curves_answer_{a.condition}.csv")),
            effects, out_path=a.out, models=models, pooling=a.pooling, condition=a.condition,
            shuffle=_read(os.path.join(a.lens_dir, f"lens_shuffle_control_answer_{a.condition}.csv")))
        print(f"wrote {out}")
    elif a.fig == "dependence":
        models = tuple(a.models.split(","))
        cells = _read(os.path.join(a.analysis_dir, f"rotation_cells_{a.condition}.csv"))
        overwrite = {}
        for m in models:
            base = os.path.join("output", f"{m}_outputs")
            ow = pd.read_parquet(os.path.join(
                base, f"{m}_causal_effects_grid_counterfactual_cumoverwrite_{a.condition}_noise.parquet"))
            sw = read_equalise(os.path.join(base, f"{m}_causal_equalise_sweep_{a.condition}.parquet"),
                                 columns=["row_id", "layer", "arm", "ld_clean", "ld_corrupt"])
            overwrite[m] = {int(l): overwrite_from_layer(ow, sw, int(l)) for l in sorted(ow["layer"].unique())}
            for l, o in overwrite[m].items():
                print(f"overwrite {m} from layer {l}: {o['estimate']:.2f} [{o['lo']:.2f}, {o['hi']:.2f}] n={o['n']}")
        out = fig_dependence(cells, overwrite, out_path=a.out, models=models)
        print(f"wrote {out}")
    elif a.fig == "dependence-generated":
        # Share of generated answers changed, every turn kept and an
        # unparseable answer treated as an answer of its own.
        models = tuple(a.models.split(","))
        gen = _read(os.path.join(a.analysis_dir, f"generation_check_{a.condition}.csv"))
        out = fig_dependence_difference(gen, out_path=a.out, models=models)
        print(f"wrote {out}")
    elif a.fig == "single-layer":
        models = tuple(a.models.split(","))
        cols = ["row_id", "layer", "arm", "ld_clean", "ld_corrupt", "ld_intervened"]
        sweeps = {m: read_equalise(os.path.join(
            "output", f"{m}_outputs", f"{m}_causal_equalise_sweep_{a.condition}.parquet"), columns=cols)
            for m in models}
        unrelated = {}
        for m in models:
            pq = os.path.join("output", f"{m}_outputs", f"{m}_causal_equalise_unrelated_{a.condition}.parquet")
            if os.path.exists(pq):
                unrelated[m] = read_equalise(pq, columns=cols)
        out = fig_single_layer(
            _read(os.path.join(a.analysis_dir, "analysis_concordance_by_layer.csv")),
            sweeps, out_path=a.out, unrelated=unrelated, models=models,
            pooling=a.pooling, condition=a.condition)
        print(f"wrote {out}")
    elif a.fig == "rotation":
        models = tuple(a.models.split(","))
        sweeps = {}
        for m in models:
            pq = os.path.join("output", f"{m}_outputs",
                              f"{m}_causal_equalise_sweep_{a.condition}.parquet")
            if not os.path.exists(pq):
                raise SystemExit(f"--fig rotation: {pq} is missing")
            sweeps[m] = read_equalise(pq, columns=["row_id", "layer", "arm", "ld_clean",
                                                     "ld_corrupt", "ld_intervened"])
        unrelated = {}
        for m in models:
            pq = os.path.join("output", f"{m}_outputs",
                              f"{m}_causal_equalise_unrelated_{a.condition}.parquet")
            if os.path.exists(pq):
                unrelated[m] = read_equalise(pq, columns=["row_id", "layer", "arm", "ld_clean",
                                                            "ld_corrupt", "ld_intervened"])
        out = fig_rotation(
            _read(os.path.join(a.analysis_dir, "analysis_concordance_by_layer.csv")),
            _read(os.path.join(a.lens_dir, f"lens_curves_answer_{a.condition}.csv")),
            sweeps, out_path=a.out, models=models, pooling=a.pooling, condition=a.condition,
            unrelated=unrelated)
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
