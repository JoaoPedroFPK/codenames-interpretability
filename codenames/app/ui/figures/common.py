"""Small helpers shared by every figure builder (all pure)."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import numpy as np
import plotly.graph_objects as go

from .. import theme


def base(mode: str, height: int, **layout) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(template=theme.template(mode), height=height, **layout)
    return fig


def layer_axis(fig: go.Figure, n_layers: int, row=None, col=None, title: str = "layer", **kw) -> None:
    args = dict(range=[-0.5, n_layers + 0.5], title_text=title, dtick=4 if n_layers > 16 else 2,
                showspikes=True, spikemode="across", spikethickness=1, spikedash="dot",
                spikecolor="#999999", **kw)
    if row is not None:
        fig.update_xaxes(row=row, col=col, **args)
    else:
        fig.update_xaxes(**args)


def peak_marks(fig: go.Figure, peaks: Sequence[int], mode: str, label: bool = True,
               yref: str = "paper", xref: str = "x", y_text: float = 1.0) -> None:
    """Dotted verticals at the two similarity peaks, labelled at the top."""
    for i, p in enumerate(peaks or []):
        fig.add_shape(type="line", x0=p, x1=p, y0=0, y1=1, xref=xref, yref=yref,
                      line=dict(color=theme.muted(mode), width=1, dash="dot"), layer="below")
        if label:
            fig.add_annotation(x=p, y=y_text, xref=xref, yref=yref, text=f"peak {i + 1}",
                               showarrow=False, yanchor="bottom", font=dict(size=10, color=theme.muted(mode)))


def layer_cursor(fig: go.Figure, layer: Optional[int], mode: str, xref: str = "x", yref: str = "paper",
                 name: str = "cursor") -> None:
    if layer is None:
        return
    fig.add_shape(type="rect", x0=layer - 0.5, x1=layer + 0.5, y0=0, y1=1, xref=xref, yref=yref,
                  fillcolor=theme.rgba("#E69F00", 0.16), line=dict(width=0), layer="below", name=name)


def band(fig: go.Figure, x, lo, hi, colour: str, alpha: float = 0.18, name: str = "",
         row=None, col=None, legendgroup: Optional[str] = None) -> None:
    lo = [None if v is None else v for v in lo]
    hi = [None if v is None else v for v in hi]
    xs = list(x) + list(x)[::-1]
    ys = list(hi) + list(lo)[::-1]
    tr = go.Scatter(x=xs, y=ys, fill="toself", fillcolor=theme.rgba(colour, alpha),
                    line=dict(width=0), hoverinfo="skip", showlegend=False, name=name,
                    legendgroup=legendgroup)
    if row is not None:
        fig.add_trace(tr, row=row, col=col)
    else:
        fig.add_trace(tr)


def ranks_desc(values: Sequence[float]) -> np.ndarray:
    """1-based ranks, highest value = rank 1 (ties broken by order)."""
    v = np.asarray(values, dtype=float)
    order = np.argsort(-v, kind="stable")
    r = np.empty(len(v), dtype=int)
    r[order] = np.arange(1, len(v) + 1)
    return r


def best_target_rank(values: Sequence[float], target_idx: Iterable[int]) -> int:
    r = ranks_desc(values)
    return int(min(r[i] for i in target_idx))


def word_kind(word: str, board: dict) -> str:
    if word in board.get("targets", []):
        return "target"
    donor = board.get("donor") or {}
    if donor and word == donor.get("target"):
        return "donor"
    return "other"


def clean_list(xs) -> List[Optional[float]]:
    out = []
    for v in xs:
        if v is None:
            out.append(None)
        else:
            f = float(v)
            out.append(None if f != f else f)
    return out
