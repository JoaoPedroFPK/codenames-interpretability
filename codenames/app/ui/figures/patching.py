"""Activation patching with a counterfactual donor: e(ℓ, role) for one turn and in aggregate."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import plotly.graph_objects as go

from .. import theme
from .common import band, base, clean_list, layer_axis

DIRECTION_LABEL = {
    "denoise": "restoring (clean state into the corrupted run): share of LD restored",
    "noise": "removing (corrupted state into the clean run): share of LD removed",
}


def roles_present(per_dir: dict, roles: Sequence[str]) -> List[str]:
    out = []
    for r in roles:
        vals = per_dir.get(r)
        if vals is None:
            continue
        if any(v is not None and v == v for v in vals):
            out.append(r)
    return out


def board_grid(board: dict, direction: str, layer: Optional[int], mode: str = "light",
               roles: Sequence[str] = theme.MAIN_ROLES) -> go.Figure:
    pt = board.get("patching")
    if not pt:
        return theme.empty_figure("No patching data for this board.", mode, height=300)
    per = pt.get(direction) or {}
    rs = roles_present(per, roles)
    if not rs:
        return theme.empty_figure("No patching rows in this direction for this board.", mode, height=300)
    L = len(next(iter(per.values()))) - 1
    z = np.array([[np.nan if v is None else v for v in per[r]] for r in rs], dtype=float)
    labels = [f"<span style='color:{theme.role_colour(r, mode)}'>■</span> {theme.ROLE_LABEL[r]}" for r in rs]
    fig = base(mode, 110 + 34 * len(rs), margin=dict(l=230, r=20, t=30, b=44))
    fig.add_trace(go.Heatmap(
        z=z, x=list(range(L + 1)), y=labels, zmin=-1, zmax=1, zmid=0, colorscale=theme.EFFECT_SCALE,
        hovertemplate="%{y}<br>layer %{x}<br>e = %{z:.3f}<extra></extra>", xgap=1, ygap=2,
        colorbar=dict(title=dict(text="e", side="right"), thickness=10, len=0.9, tickvals=[-1, -0.5, 0, 0.5, 1]),
    ))
    if layer is not None:
        fig.add_shape(type="rect", x0=layer - 0.5, x1=layer + 0.5, y0=-0.5, y1=len(rs) - 0.5,
                      line=dict(color=theme.ink(mode), width=2), fillcolor="rgba(0,0,0,0)")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    layer_axis(fig, L)
    fig.update_xaxes(showgrid=False, showspikes=False)
    return fig


def board_curves(board: dict, agg: Optional[dict], direction: str, layer: Optional[int], peaks: Sequence[int],
                 mode: str = "light", roles: Sequence[str] = ("hint", "cand_target", "p_read")) -> go.Figure:
    pt = board.get("patching")
    if not pt:
        return theme.empty_figure("No patching data for this board.", mode, height=360)
    per = pt.get(direction) or {}
    L = len(next(iter(per.values()))) - 1
    x = list(range(L + 1))
    fig = base(mode, 360, hovermode="x unified")
    for r in roles_present(per, roles):
        col = theme.role_colour(r, mode)
        if agg and agg.get("patching") and r in agg["patching"].get(direction, {}):
            a = agg["patching"][direction][r]
            fig.add_trace(go.Scatter(x=x, y=clean_list(a["mean"]), mode="lines", name=f"{theme.ROLE_LABEL[r]} (all turns)",
                                     line=dict(color=theme.rgba(col, 0.45), width=5), showlegend=False,
                                     hovertemplate="mean over turns %{y:.3f}<extra>" + theme.ROLE_LABEL[r] + "</extra>"))
        fig.add_trace(go.Scatter(x=x, y=clean_list(per[r]), mode="lines+markers", name=theme.ROLE_LABEL[r],
                                 line=dict(color=col, width=1.8), marker=dict(size=5),
                                 hovertemplate="this turn %{y:.3f}<extra>" + theme.ROLE_LABEL[r] + "</extra>"))
    fig.add_hline(y=0, line=dict(color=theme.muted(mode), width=1))
    fig.add_hline(y=1, line=dict(color=theme.muted(mode), width=1, dash="dot"))
    for p in peaks or []:
        fig.add_vline(x=p, line=dict(color=theme.muted(mode), width=1, dash="dot"))
    if layer is not None:
        fig.add_vrect(x0=layer - 0.5, x1=layer + 0.5, fillcolor=theme.rgba(theme.ORANGE, 0.16), line_width=0,
                      layer="below")
    layer_axis(fig, L)
    fig.update_yaxes(title_text="e (thin: this turn; thick: mean)", range=[-0.4, 1.3])
    return fig


def ld_number_line(ld_clean: float, ld_corrupt: float, e: Optional[float], direction: str, role: str,
                   mode: str = "light") -> go.Figure:
    """Where LD_patched sits between LD_corrupt and LD_clean for one cell."""
    fig = base(mode, 190, margin=dict(l=20, r=20, t=20, b=40), showlegend=False)
    lo, hi = min(ld_clean, ld_corrupt), max(ld_clean, ld_corrupt)
    pts = [(ld_corrupt, "LD corrupt", theme.WORD["donor"]), (ld_clean, "LD clean", theme.WORD["target"])]
    patched = None
    if e is not None and e == e:
        if direction == "denoise":
            patched = ld_corrupt + e * (ld_clean - ld_corrupt)
        else:
            patched = ld_clean - e * (ld_clean - ld_corrupt)
        pts.append((patched, "LD patched", theme.role_colour(role, mode)))
        lo, hi = min(lo, patched), max(hi, patched)
    span = hi - lo if hi > lo else 1.0
    fig.add_shape(type="line", x0=lo - 0.1 * span, x1=hi + 0.1 * span, y0=0, y1=0,
                  line=dict(color=theme.muted(mode), width=1))
    fig.add_shape(type="line", x0=0, x1=0, y0=-0.25, y1=0.25, line=dict(color=theme.muted(mode), width=1, dash="dot"))
    fig.add_annotation(x=0, y=0.3, text="0 (tie)", showarrow=False, font=dict(size=10, color=theme.muted(mode)))
    if patched is not None:
        start = ld_corrupt if direction == "denoise" else ld_clean
        fig.add_shape(type="rect", x0=min(start, patched), x1=max(start, patched), y0=-0.08, y1=0.08,
                      fillcolor=theme.rgba(theme.role_colour(role, mode), 0.35), line=dict(width=0))
    for i, (v, lab, c) in enumerate(pts):
        fig.add_trace(go.Scatter(x=[v], y=[0], mode="markers", marker=dict(size=16 if lab == "LD patched" else 13,
                                                                            color=c, symbol="diamond" if lab == "LD patched" else "circle",
                                                                            line=dict(width=1, color=theme.ink(mode))),
                                 hovertemplate=f"{lab} = {v:+.2f} logits<extra></extra>"))
        up = lab == "LD patched"
        fig.add_annotation(x=v, y=0.3 if up else -0.3, text=f"{lab}<br><b>{v:+.2f}</b>", showarrow=False,
                           font=dict(size=11, color=c), yanchor="bottom" if up else "top")
    fig.update_yaxes(visible=False, range=[-0.9, 0.9])
    fig.update_xaxes(title_text="logit(target) − logit(donor's target) at p_read", zeroline=False,
                     range=[lo - 0.15 * span, hi + 0.15 * span])
    return fig


def aggregate_curves(agg: dict, direction: str, peaks: Sequence[int], mode: str = "light",
                     roles: Sequence[str] = theme.MAIN_ROLES, emergence: Optional[int] = None,
                     height: int = 420) -> go.Figure:
    pt = agg.get("patching")
    if not pt:
        return theme.empty_figure("This model was not patched.", mode, height=height)
    per = pt.get(direction) or {}
    rs = [r for r in roles if r in per and any(v is not None and v == v for v in per[r]["mean"])]
    L = len(agg["layers"]) - 1
    x = list(range(L + 1))
    fig = base(mode, height, hovermode="x unified")
    for i, p in enumerate(peaks or []):
        fig.add_vrect(x0=p - 0.5, x1=p + 0.5, fillcolor=theme.PEAK_BAND, line_width=0, layer="below")
    null = (pt.get("null") or {}).get(direction)
    if null is not None:
        fig.add_trace(go.Scatter(x=x, y=clean_list(null), mode="lines", name="random positions (count-matched)",
                                 line=dict(color=theme.NULL, width=1.5, dash="dash"),
                                 hovertemplate="random positions %{y:.3f}<extra></extra>"))
    thr = (pt.get("perm_threshold") or {}).get(direction)
    if thr:
        fig.add_hline(y=thr, line=dict(color=theme.NULL, width=1, dash="dot"),
                      annotation_text=f"permutation threshold {thr:.3f}", annotation_position="top right",
                      annotation_font=dict(size=10, color=theme.muted(mode)))
    for r in rs:
        col = theme.role_colour(r, mode)
        band(fig, x, clean_list(per[r]["lo"]), clean_list(per[r]["hi"]), col, alpha=0.16)
        fig.add_trace(go.Scatter(x=x, y=clean_list(per[r]["mean"]), mode="lines+markers", name=theme.ROLE_LABEL[r],
                                 line=dict(color=col, width=2), marker=dict(size=4),
                                 hovertemplate="%{y:.3f}<extra>" + theme.ROLE_LABEL[r] + "</extra>"))
    if emergence is not None:
        fig.add_vline(x=emergence, line=dict(color=theme.muted(mode), width=1, dash="dashdot"),
                      annotation_text="lens at 90% of final", annotation_position="top left",
                      annotation_font=dict(size=10, color=theme.muted(mode)))
    fig.add_hline(y=0, line=dict(color=theme.muted(mode), width=1))
    layer_axis(fig, L)
    fig.update_yaxes(title_text="mean e" + (" (restored)" if direction == "denoise" else " (removed)"),
                     range=[-0.1, 1.1])
    return fig
