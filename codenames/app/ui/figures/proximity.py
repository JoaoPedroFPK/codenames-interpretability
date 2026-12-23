"""Vector proximity: the hint-to-candidate cosine of one board, layer by layer."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .. import theme
from .common import band, base, best_target_rank, layer_axis, layer_cursor, peak_marks, ranks_desc, word_kind


def _cos(board: dict) -> np.ndarray:
    return np.asarray(board["cosine"], dtype=float)


def _answer(board: dict) -> Optional[str]:
    return board.get("answer")


def bar_height(board: dict) -> int:
    return 70 + 22 * len(board["candidates"])


def cosine_bar(board: dict, layer: int, mode: str = "light") -> go.Figure:
    """Candidates sorted by cosine to the hint at one layer."""
    cos = _cos(board)
    cands = board["candidates"]
    vals = cos[layer]
    order = np.argsort(-vals, kind="stable")
    r = ranks_desc(vals)
    words = [cands[i] for i in order]
    kinds = [word_kind(w, board) for w in words]
    ans = _answer(board)
    colours = [theme.WORD[k] for k in kinds]
    lw = [3 if w == ans else 0 for w in words]
    labels = [f"{w}  ◆" if w == ans else w for w in words]
    fig = base(mode, bar_height(board), margin=dict(l=110, r=24, t=34, b=44), bargap=0.25)
    fig.add_trace(go.Bar(
        x=vals[order], y=labels, orientation="h", marker=dict(color=colours, line=dict(width=lw, color=theme.ink(mode))),
        customdata=np.stack([r[order], [theme.WORD_LABEL[k] for k in kinds],
                             ["yes" if w == ans else "no" for w in words]], axis=1),
        hovertemplate="<b>%{y}</b><br>cosine to hint %{x:.4f}<br>rank %{customdata[0]} of " + str(len(cands)) +
                      "<br>%{customdata[1]}<br>model's answer: %{customdata[2]}<extra></extra>",
        showlegend=False,
    ))
    lo, hi = float(np.nanmin(cos)), float(np.nanmax(cos))
    pad = 0.04 * (hi - lo + 1e-9)
    mean = float(np.mean(vals))
    fig.add_shape(type="line", x0=mean, x1=mean, y0=0, y1=1, yref="paper",
                  line=dict(color=theme.muted(mode), width=1, dash="dash"))
    fig.add_annotation(x=mean, y=1, yref="paper", text="pool mean", showarrow=False, yanchor="bottom",
                       font=dict(size=10, color=theme.muted(mode)))
    fig.update_xaxes(range=[lo - pad, hi + pad], title_text=f"cosine to the hint at layer {layer} (axis fixed across layers)",
                     zeroline=True)
    fig.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=labels, tickfont=dict(size=12))
    return fig


def _tick_label(word: str, board: dict) -> str:
    kind = word_kind(word, board)
    mark = " ◆" if word == _answer(board) else ""
    if kind == "other":
        return word + mark
    return f"<span style='color:{theme.WORD[kind]}'><b>{word}</b></span>{mark}"


def cosine_heatmap(board: dict, layer: Optional[int], peaks: Sequence[int], mode: str = "light",
                   centred: bool = True) -> go.Figure:
    """Candidates x layers. ``centred`` subtracts each layer's pool mean, which
    removes the anisotropy baseline that otherwise dominates the colour."""
    cos = _cos(board)
    cands = board["candidates"]
    L = cos.shape[0] - 1
    z = cos - cos.mean(axis=1, keepdims=True) if centred else cos
    ranks = np.stack([ranks_desc(row) for row in cos])  # layer x cand
    fig = base(mode, 90 + 20 * len(cands), margin=dict(l=120, r=20, t=30, b=44))
    zmax = float(np.nanmax(np.abs(z))) if centred else None
    fig.add_trace(go.Heatmap(
        z=z.T, x=list(range(L + 1)), y=[_tick_label(w, board) for w in cands],
        colorscale="RdBu_r" if centred else theme.COSINE_SCALE, zmid=0 if centred else None,
        zmin=-zmax if centred else None, zmax=zmax if centred else None,
        customdata=np.stack([cos.T, ranks.T], axis=-1),
        hovertemplate="%{y}<br>layer %{x}<br>cosine %{customdata[0]:.4f}<br>rank %{customdata[1]}"
                      + ("<br>minus pool mean %{z:+.4f}" if centred else "") + "<extra></extra>",
        colorbar=dict(title=dict(text="cos − mean" if centred else "cosine", side="top"), thickness=10, len=0.8),
        xgap=1, ygap=1,
    ))
    if layer is not None:
        fig.add_shape(type="rect", x0=layer - 0.5, x1=layer + 0.5, y0=-0.5, y1=len(cands) - 0.5,
                      line=dict(color=theme.ORANGE, width=2.5), fillcolor="rgba(0,0,0,0)")
    for i, p in enumerate(peaks or []):
        fig.add_annotation(x=p, y=1, yref="paper", text=f"peak {i + 1}", showarrow=False, yanchor="bottom",
                           font=dict(size=10, color=theme.muted(mode)))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11), showgrid=False)
    layer_axis(fig, L)
    fig.update_xaxes(showgrid=False, showspikes=False)
    return fig


def target_rank(board: dict, agg: Optional[dict], layer: Optional[int], peaks: Sequence[int],
                mode: str = "light") -> go.Figure:
    """This board's target rank by cosine across depth, over the all-turn top-1 curve."""
    cos = _cos(board)
    cands = board["candidates"]
    L = cos.shape[0] - 1
    t_idx = [cands.index(t) for t in board["targets"] if t in cands]
    x = list(range(L + 1))
    trank = [best_target_rank(cos[i], t_idx) for i in x]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, row_heights=[0.55, 0.45],
                        subplot_titles=("this board: rank of the target by cosine (1 = nearest)",
                                        "all turns: fraction with a target ranked first, g(ℓ)"))
    fig.update_layout(template=theme.template(mode), height=430, margin=dict(l=56, r=20, t=64, b=44),
                      hovermode="x unified", legend=dict(y=1.13, x=1, xanchor="right"))
    fig.add_trace(go.Scatter(x=x, y=trank, mode="lines+markers", name="target",
                             line=dict(color=theme.WORD["target"], width=2), marker=dict(size=6),
                             hovertemplate="target rank %{y}<extra></extra>"), row=1, col=1)
    donor = board.get("donor")
    if donor and donor.get("target") in cands:
        d = cands.index(donor["target"])
        drank = [int(ranks_desc(cos[i])[d]) for i in x]
        fig.add_trace(go.Scatter(x=x, y=drank, mode="lines", name="donor's target",
                                 line=dict(color=theme.WORD["donor"], width=1.5, dash="dot"),
                                 hovertemplate="donor's target rank %{y}<extra></extra>"), row=1, col=1)
    fig.update_yaxes(autorange="reversed", range=None, title_text="rank", row=1, col=1, dtick=2 if len(cands) <= 12 else 4)
    fig.update_yaxes(range=[len(cands) + 0.5, 0.5], row=1, col=1)
    if agg is not None:
        g = agg["geometry"]
        band(fig, x, g["lo"], g["hi"], theme.MUTED[mode], row=2, col=1)
        fig.add_trace(go.Scatter(x=x, y=g["top1"], mode="lines", name="g(ℓ), all turns",
                                 line=dict(color=theme.ink(mode), width=2),
                                 hovertemplate="g(ℓ) %{y:.3f}<extra></extra>"), row=2, col=1)
        if g.get("random_init"):
            fig.add_trace(go.Scatter(x=x, y=g["random_init"], mode="lines", name="random-init model",
                                     line=dict(color=theme.NULL, width=1.5, dash="dash"),
                                     hovertemplate="random init %{y:.3f}<extra></extra>"), row=2, col=1)
        fig.update_yaxes(range=[0, 0.65], title_text="top-1", row=2, col=1)
    for p in peaks or []:
        for r in (1, 2):
            fig.add_vline(x=p, line=dict(color=theme.muted(mode), width=1, dash="dot"), row=r, col=1)
    if layer is not None:
        for r in (1, 2):
            fig.add_vrect(x0=layer - 0.5, x1=layer + 0.5, fillcolor=theme.rgba(theme.ORANGE, 0.16),
                          line_width=0, layer="below", row=r, col=1)
    layer_axis(fig, L, row=2, col=1)
    fig.update_xaxes(range=[-0.5, L + 0.5], row=1, col=1)
    for a in fig.layout.annotations:
        a.font = dict(size=12, color=theme.muted(mode))
        a.x = 0
        a.xanchor = "left"
    return fig


def angle_view(board: dict, layer: int, mode: str = "light", zoom: bool = True) -> go.Figure:
    """Each candidate at its exact angle to the hint (arccos of the cosine).

    Angles to the hint are the one thing a cosine ranking depends on; this view
    shows them exactly for every board. Distances between candidates are not
    shown (they are not part of the measurement)."""
    cos = _cos(board)
    cands = board["candidates"]
    ang_all = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    lo = float(np.floor(np.nanmin(ang_all) / 5) * 5) - 5
    hi = float(np.ceil(np.nanmax(ang_all) / 5) * 5) + 5
    ang = ang_all[layer]
    n = len(cands)
    radius = 0.45 + 0.55 * (np.arange(n) + 0.5) / n  # fixed per word: alphabetical
    kinds = [word_kind(w, board) for w in cands]
    ans = _answer(board)
    fig = base(mode, 470, margin=dict(l=30, r=30, t=30, b=30), showlegend=False)
    for i, w in enumerate(cands):
        fig.add_trace(go.Scatterpolar(r=[0, radius[i]], theta=[ang[i], ang[i]], mode="lines",
                                      line=dict(color=theme.rgba(theme.WORD[kinds[i]], 0.55 if kinds[i] != "other" else 0.3),
                                                width=2.5 if kinds[i] != "other" else 1),
                                      hoverinfo="skip"))
    fig.add_trace(go.Scatterpolar(
        r=radius, theta=ang, mode="markers+text", text=[f"{w} ◆" if w == ans else w for w in cands],
        textposition="middle right", textfont=dict(size=11, color=[theme.WORD[k] if k != "other" else theme.muted(mode) for k in kinds]),
        marker=dict(size=[11 if k != "other" else 7 for k in kinds], color=[theme.WORD[k] for k in kinds],
                    line=dict(width=[2.5 if w == ans else 0 for w in cands], color=theme.ink(mode))),
        customdata=np.stack([cos[layer], ranks_desc(cos[layer])], axis=1),
        hovertemplate="<b>%{text}</b><br>angle to hint %{theta:.2f}°<br>cosine %{customdata[0]:.4f}"
                      "<br>rank %{customdata[1]}<extra></extra>",
    ))
    zlo = max(0.0, lo) if zoom else 0.0
    if not zoom or zlo == 0.0:
        fig.add_trace(go.Scatterpolar(r=[0, 1.05], theta=[0, 0], mode="lines+text", text=["", "hint: " + board["hint"]],
                                      textposition="top center",
                                      line=dict(color=theme.WORD["hint"], width=3), hoverinfo="skip",
                                      textfont=dict(color=theme.WORD["hint"], size=12)))
    fig.update_layout(polar=dict(
        sector=[zlo, min(180, hi)], bgcolor="rgba(0,0,0,0)",
        angularaxis=dict(direction="counterclockwise", rotation=0, tickfont=dict(size=10, color=theme.muted(mode)),
                         gridcolor=theme._GRID[mode], linecolor=theme._AXIS[mode], ticksuffix="°"),
        radialaxis=dict(visible=False, range=[0, 1.12]),
    ))
    note = (f"zoomed to {zlo:.0f}°–{hi:.0f}°: the hint “{board['hint']}” lies along 0°, below this wedge"
            if zoom and zlo > 0 else f"angles to the hint “{board['hint']}” at layer {layer}")
    fig.add_annotation(text=note + "; fixed for this board across layers", x=0.5, y=-0.03, xref="paper", yref="paper",
                       showarrow=False, font=dict(size=11, color=theme.muted(mode)))
    return fig


def projection_map(board: dict, layer: int, mode: str = "light") -> go.Figure:
    """Hint-centred map at one layer: each candidate's distance from the hint
    (centre) is its exact angle to the hint in degrees; its direction around the
    centre is the 2D projection of its component orthogonal to the hint. Axes
    are fixed across layers for the board."""
    proj = board.get("projection")
    if not proj:
        return theme.empty_figure("No stored vectors for this board.", mode, height=470)
    pts_all = np.asarray([[[np.nan if v is None else v for v in p] for p in row] for row in proj["points"]],
                         dtype=float)  # layer x (1+n) x 2
    pts = pts_all[layer]
    cands = board["candidates"]
    kinds = ["hint"] + [word_kind(w, board) for w in cands]
    words = [board["hint"]] + list(cands)
    ans = _answer(board)
    rmax = float(np.nanmax(np.hypot(pts_all[..., 0], pts_all[..., 1]))) * 1.08
    cos = _cos(board)[layer]
    fig = base(mode, 470, margin=dict(l=30, r=30, t=34, b=30), showlegend=False)
    # rings of equal angle to the hint (every 15 degrees)
    t = np.linspace(0, 2 * np.pi, 120)
    for deg in range(15, int(rmax) + 1, 15):
        fig.add_trace(go.Scatter(x=deg * np.cos(t), y=deg * np.sin(t), mode="lines", hoverinfo="skip",
                                 line=dict(color=theme.rgba("#9AA0A6", 0.28), width=1, dash="dot")))
        fig.add_annotation(x=deg * np.cos(np.pi / 4), y=deg * np.sin(np.pi / 4), text=f"{deg}°", showarrow=False,
                           font=dict(size=9, color=theme.muted(mode)))
    lx, ly = [], []
    for i in range(1, len(words)):
        lx += [pts[0, 0], pts[i, 0], None]
        ly += [pts[0, 1], pts[i, 1], None]
    fig.add_trace(go.Scatter(x=lx, y=ly, mode="lines", line=dict(color=theme.rgba("#9AA0A6", 0.3), width=1),
                             hoverinfo="skip"))
    ang = [None] + [float(np.degrees(np.arccos(np.clip(c, -1, 1)))) if c is not None and c == c else None
                    for c in cos]
    custom = [["—", "—"]] + [[f"{c:.4f}" if c is not None else "—", f"{a:.2f}°" if a is not None else "—"]
                             for c, a in zip(cos, ang[1:])]
    fig.add_trace(go.Scatter(
        x=pts[:, 0], y=pts[:, 1], mode="markers+text",
        text=[f"{w} ◆" if w == ans else w for w in words], textposition="top center",
        textfont=dict(size=11, color=[theme.WORD[k] if k != "other" else theme.muted(mode) for k in kinds]),
        marker=dict(size=[14] + [11 if k != "other" else 8 for k in kinds[1:]],
                    color=[theme.WORD[k] for k in kinds], symbol=["star"] + ["circle"] * len(cands),
                    line=dict(width=[0] + [2.5 if w == ans else 0 for w in cands], color=theme.ink(mode))),
        customdata=custom,
        hovertemplate="<b>%{text}</b><br>cosine to hint %{customdata[0]}<br>angle %{customdata[1]}<extra></extra>",
    ))
    ex = (proj.get("explained") or [None] * len(pts_all))[layer]
    note = "distance from the hint = exact angle"
    if ex is not None:
        note += f"; directions keep {100 * ex:.0f}% of the off-hint spread at this layer"
    fig.add_annotation(text=note, x=0.5, y=1.02, xref="paper", yref="paper", showarrow=False,
                       font=dict(size=11, color=theme.muted(mode)))
    fig.update_xaxes(range=[-rmax, rmax], showgrid=False, zeroline=False, showticklabels=False, showline=False,
                     ticks="")
    fig.update_yaxes(range=[-rmax, rmax], showgrid=False, zeroline=False, showticklabels=False,
                     scaleanchor="x", scaleratio=1)
    return fig


def geometry_curves(aggs: dict, labels: dict, mode: str = "light", normalise: bool = False,
                    peaks: Optional[dict] = None, show_margin: bool = False) -> go.Figure:
    """g(ℓ) for several models (Results page and the proximity method page)."""
    fig = base(mode, 400, hovermode="x unified")
    for m, agg in aggs.items():
        g = agg["geometry"]
        L = len(g["top1"]) - 1
        x = [i / L for i in range(L + 1)] if normalise else list(range(L + 1))
        y = g["margin"] if show_margin and g.get("margin") else g["top1"]
        if not show_margin:
            band(fig, x, g["lo"], g["hi"], theme.MODEL.get(m, theme.GREY), alpha=0.15)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=labels.get(m, m),
                                 line=dict(color=theme.MODEL.get(m, theme.GREY), width=2.2),
                                 customdata=list(range(L + 1)),
                                 hovertemplate=labels.get(m, m) + ": %{y:.3f} (layer %{customdata})<extra></extra>"))
        if peaks and m in peaks:
            for p in peaks[m]:
                fig.add_trace(go.Scatter(x=[p / L if normalise else p], y=[y[p]], mode="markers",
                                         marker=dict(symbol="triangle-down", size=11, color=theme.MODEL.get(m)),
                                         showlegend=False, hoverinfo="skip"))
        gen = agg.get("generation", {}).get("accuracy")
        if gen and not show_margin:
            fig.add_hline(y=gen, line=dict(color=theme.MODEL.get(m, theme.GREY), width=1, dash="dot"))
    first = next(iter(aggs.values()))
    if first["geometry"].get("random_init") and not show_margin:
        ri = first["geometry"]["random_init"]
        L = len(ri) - 1
        x = [i / L for i in range(L + 1)] if normalise else list(range(L + 1))
        fig.add_trace(go.Scatter(x=x, y=ri, mode="lines", name="random-init model",
                                 line=dict(color=theme.NULL, width=1.5, dash="dash"),
                                 hovertemplate="random init: %{y:.3f}<extra></extra>"))
    hum = first.get("generation", {}).get("human")
    if hum and not show_margin:
        fig.add_hline(y=hum, line=dict(color=theme.ink(mode), width=1),
                      annotation_text="human guessers", annotation_position="top left",
                      annotation_font=dict(size=10, color=theme.muted(mode)))
    fig.update_xaxes(title_text="relative depth (layer / last layer)" if normalise else "layer",
                     range=[-0.02, 1.02] if normalise else None)
    fig.update_yaxes(title_text="standardised margin" if show_margin else "top-1: a target is nearest",
                     range=None if show_margin else [0, 0.75])
    return fig
