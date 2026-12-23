"""Logit lens (raw and tuned) at the output position p_read."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .. import theme
from .common import band, base, best_target_rank, layer_axis, ranks_desc, word_kind


def _shuffle_null(fig, x, value, colour, mode, row=None, col=None, legend=True):
    """The shuffled-label control's 97.5th percentile: a line per layer, or a
    constant when only one value is known."""
    if value is None:
        return
    name = "shuffled labels, 97.5th pct"
    if isinstance(value, (list, tuple)):
        fig.add_trace(go.Scatter(x=x, y=value, mode="lines", name=name, legendgroup="shuffle", showlegend=legend,
                                 line=dict(color=colour, width=1, dash="dot"),
                                 hovertemplate="shuffle p97.5 %{y:.3f}<extra></extra>"), row=row, col=col)
    else:
        fig.add_hline(y=value, line=dict(color=colour, width=1, dash="dot"), row=row, col=col,
                      annotation_text=name, annotation_position="top right",
                      annotation_font=dict(size=10, color=theme.muted(mode)))


def lens_rank(board: dict, agg: Optional[dict], layer: Optional[int], peaks: Sequence[int],
              mode: str = "light") -> go.Figure:
    lens = board.get("lens")
    cands = board["candidates"]
    t_idx = [cands.index(t) for t in board["targets"] if t in cands]
    cos = np.asarray(board["cosine"], dtype=float)
    L = cos.shape[0] - 1
    x = list(range(L + 1))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, row_heights=[0.55, 0.45],
                        subplot_titles=("this board: rank of the target at p_read (1 = the lens's top candidate)",
                                        "all parseable turns: fraction with a target first at p_read, L(ℓ)"))
    fig.update_layout(template=theme.template(mode), height=440, margin=dict(l=56, r=20, t=64, b=44),
                      hovermode="x unified", legend=dict(y=1.13, x=1, xanchor="right"))
    fig.add_trace(go.Scatter(x=x, y=[best_target_rank(cos[i], t_idx) for i in x], mode="lines",
                             name="by cosine (for comparison)", line=dict(color=theme.NULL, width=1.5),
                             hovertemplate="cosine rank %{y}<extra></extra>"), row=1, col=1)
    colour = theme.MODEL.get(board.get("model"), theme.GREEN)
    if lens:
        for kind in ("raw", "tuned"):
            arr = np.asarray(lens[kind], dtype=float)
            fig.add_trace(go.Scatter(x=x, y=[best_target_rank(arr[i], t_idx) for i in x], mode="lines+markers",
                                     name=f"{kind} lens", line=dict(color=colour, width=2.2 if kind == "raw" else 1.8,
                                                                    dash=theme.LENS_DASH[kind]),
                                     marker=dict(size=5 if kind == "raw" else 0),
                                     hovertemplate=f"{kind} lens rank " + "%{y}<extra></extra>"), row=1, col=1)
    fig.update_yaxes(range=[len(cands) + 0.5, 0.5], title_text="rank", row=1, col=1)
    if agg is not None and agg.get("lens"):
        ln = agg["lens"]
        if ln.get("random_init"):
            fig.add_trace(go.Scatter(x=x, y=ln["random_init"], mode="lines", name="random-init lens",
                                     line=dict(color=theme.NULL, width=1.2, dash="dash"),
                                     hovertemplate="random init %{y:.3f}<extra></extra>"), row=2, col=1)
        _shuffle_null(fig, x, ln.get("shuffle_p975"), theme.NULL, mode, row=2, col=1)
        for kind in ("raw", "tuned"):
            c = ln.get(kind)
            if not c:
                continue
            if kind == "raw":
                band(fig, x, c["lo"], c["hi"], colour, row=2, col=1)
            fig.add_trace(go.Scatter(x=x, y=c["top1"], mode="lines", name=f"{kind} lens, all turns",
                                     line=dict(color=colour, width=2 if kind == "raw" else 1.5, dash=theme.LENS_DASH[kind]),
                                     showlegend=False,
                                     hovertemplate=f"{kind} L(ℓ) " + "%{y:.3f}<extra></extra>"), row=2, col=1)
        g = agg["geometry"]["top1"]
        fig.add_trace(go.Scatter(x=x, y=g, mode="lines", name="g(ℓ) similarity", showlegend=False,
                                 line=dict(color=theme.NULL, width=1.5),
                                 hovertemplate="g(ℓ) %{y:.3f}<extra></extra>"), row=2, col=1)
        fig.update_yaxes(range=[0, 0.8], title_text="top-1", row=2, col=1)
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


def lens_vs_cosine(board: dict, layer: int, kind: str = "raw", mode: str = "light") -> go.Figure:
    """Slope chart: each candidate's rank by cosine (left) and by the lens at p_read (right)."""
    lens = board.get("lens")
    cands = board["candidates"]
    n = len(cands)
    if not lens:
        return theme.empty_figure("No lens readout for this board.", mode, height=80 + 22 * n)
    cos = np.asarray(board["cosine"], dtype=float)[layer]
    lg = np.asarray(lens[kind], dtype=float)[layer]
    rc, rl = ranks_desc(cos), ranks_desc(lg)
    # candidate-restricted softmax: the lens's probabilities over the board
    p = np.exp(lg - lg.max())
    p = p / p.sum()
    ans = board.get("answer")
    fig = base(mode, 80 + 22 * n, margin=dict(l=130, r=150, t=40, b=20), showlegend=False)
    order = sorted(range(n), key=lambda i: (word_kind(cands[i], board) != "other", -i))
    for i in order:
        k = word_kind(cands[i], board)
        c = theme.WORD[k]
        emph = k != "other"
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[rc[i], rl[i]], mode="lines+markers",
            line=dict(color=c if emph else theme.rgba(theme.GREY, 0.55), width=2.6 if emph else 1.2),
            marker=dict(size=9 if emph else 6, color=c,
                        line=dict(width=2.5 if cands[i] == ans else 0, color=theme.ink(mode))),
            hovertemplate=(f"<b>{cands[i]}</b><br>cosine rank {rc[i]} (cos {cos[i]:.4f})<br>{kind} lens rank {rl[i]} "
                           f"(logit {lg[i]:.2f}, p over board {p[i]:.3f})<extra></extra>"),
        ))
    fig.update_yaxes(range=[n + 0.6, 0.4], tickvals=list(range(1, n + 1)),
                     ticktext=[_lbl(cands[int(np.where(rc == r)[0][0])], board) for r in range(1, n + 1)],
                     showgrid=False, tickfont=dict(size=11))
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[n + 0.6, 0.4],
                                  tickvals=list(range(1, n + 1)),
                                  ticktext=[_lbl(cands[int(np.where(rl == r)[0][0])], board,
                                                 extra=f" {p[int(np.where(rl == r)[0][0])]:.2f}") for r in range(1, n + 1)],
                                  showgrid=False, tickfont=dict(size=11)))
    fig.add_trace(go.Scatter(x=[None], y=[None], yaxis="y2", showlegend=False, hoverinfo="skip"))
    fig.update_xaxes(range=[-0.08, 1.08], tickvals=[0, 1], ticktext=["by cosine", f"by {kind} lens at p_read"],
                     side="top", showgrid=False, showline=False, ticks="")
    return fig


def _lbl(word: str, board: dict, extra: str = "") -> str:
    k = word_kind(word, board)
    mark = " ◆" if word == board.get("answer") else ""
    if k == "other":
        return f"{word}{mark}{extra}"
    return f"<span style='color:{theme.WORD[k]}'><b>{word}</b></span>{mark}{extra}"


def lens_curves(aggs: dict, labels: dict, mode: str = "light", normalise: bool = False) -> go.Figure:
    """L(ℓ) raw and tuned for every model, against similarity and the null."""
    fig = base(mode, 400, hovermode="x unified")
    null_done = False
    for m, agg in aggs.items():
        ln = agg.get("lens")
        if not ln:
            continue
        L = len(ln["raw"]["top1"]) - 1
        x = [i / L for i in range(L + 1)] if normalise else list(range(L + 1))
        col = theme.MODEL.get(m, theme.GREY)
        if ln["raw"].get("lo"):
            band(fig, x, ln["raw"]["lo"], ln["raw"]["hi"], col, alpha=0.15)
        for kind in ("raw", "tuned"):
            if not ln.get(kind):
                continue
            fig.add_trace(go.Scatter(x=x, y=ln[kind]["top1"], mode="lines", name=f"{labels.get(m, m)} {kind}",
                                     line=dict(color=col, width=2.2 if kind == "raw" else 1.5, dash=theme.LENS_DASH[kind]),
                                     customdata=list(range(L + 1)),
                                     hovertemplate=f"{labels.get(m, m)} {kind}: " + "%{y:.3f} (layer %{customdata})<extra></extra>"))
        if ln.get("shuffle_p975") is not None:
            _shuffle_null(fig, x, ln["shuffle_p975"], col, mode, legend=not null_done)
            null_done = True
    fig.update_xaxes(title_text="relative depth" if normalise else "layer")
    fig.update_yaxes(title_text="top-1 at p_read: a target is first", range=[0, 0.8])
    return fig
