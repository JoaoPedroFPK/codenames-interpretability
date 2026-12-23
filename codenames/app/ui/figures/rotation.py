"""Equalising the hint-to-candidate cosines, its control, and what follows."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import plotly.graph_objects as go

from .. import theme
from .common import band, base, clean_list, layer_axis, word_kind


def _share_removed(ld_clean: float, ld_corrupt: float, ld_int) -> list:
    d = ld_clean - ld_corrupt
    out = []
    for v in ld_int:
        if v is None or d == 0:
            out.append(None)
        else:
            out.append(100.0 * (ld_clean - v) / d)
    return out


def board_arms(board: dict, layer: Optional[int], peaks: Sequence[int], mode: str = "light",
               arms: Sequence[str] = theme.ARMS) -> go.Figure:
    rot = board.get("rotation")
    if not rot:
        return theme.empty_figure("No rotation data for this board.", mode, height=360)
    L = len(rot["cos_pool_mean"]) - 1
    x = list(range(L + 1))
    fig = base(mode, 360, hovermode="x unified")
    for a in arms:
        if a not in rot["arms"]:
            continue
        ld = rot["arms"][a]["ld"]
        sh = _share_removed(rot["ld_clean"], rot["ld_corrupt"], ld)
        fig.add_trace(go.Scatter(x=x, y=sh, mode="lines+markers", name=theme.ARM_LABEL[a],
                                 line=dict(color=theme.ARM[a], width=2.2 if a == "equalise" else 1.6, dash=theme.ARM_DASH[a]),
                                 marker=dict(size=4), customdata=clean_list(ld),
                                 hovertemplate="%{y:.2f}% removed (LD %{customdata:+.2f})<extra>" + a + "</extra>"))
    fig.add_hline(y=0, line=dict(color=theme.muted(mode), width=1))
    for p in peaks or []:
        fig.add_vline(x=p, line=dict(color=theme.muted(mode), width=1, dash="dot"))
    if layer is not None:
        fig.add_vrect(x0=layer - 0.5, x1=layer + 0.5, fillcolor=theme.rgba(theme.ORANGE, 0.16), line_width=0,
                      layer="below")
    layer_axis(fig, L)
    fig.update_yaxes(title_text="share of this turn's LD removed (%)", ticksuffix="%")
    return fig


def _after_others(cos_row: np.ndarray, arm: str, t_idx: Sequence[int]) -> np.ndarray:
    if arm == "equalise":
        return np.full_like(cos_row, cos_row.mean())
    if arm == "hold_target":
        moved = [i for i in range(len(cos_row)) if i not in t_idx]
        out = cos_row.copy()
        out[moved] = cos_row[moved].mean()
        return out
    return cos_row.copy()


def angle_diagram(board: dict, layer: int, arm: str = "equalise", mode: str = "light") -> go.Figure:
    """Each candidate's angle to the hint before (hollow) and after (filled) the arm, at one layer.

    A dumbbell per word on a true angle axis: arrows show where the arm moves
    it; the dashed line is the pool-mean angle that equalise moves every word to."""
    rot = board.get("rotation")
    if not rot:
        return theme.empty_figure("No rotation data for this board.", mode, height=420)
    cands = board["candidates"]
    t_idx = [cands.index(t) for t in board["targets"] if t in cands]
    cos = np.asarray(board["cosine"], dtype=float)[layer]
    after = _after_others(cos, arm, t_idx)
    donor_word = (board.get("donor") or {}).get("target")
    tb, db = rot["cos_target_before"][layer], rot["cos_donor_before"][layer]
    ta, da = rot["arms"][arm]["cos_target_after"][layer], rot["arms"][arm]["cos_donor_after"][layer]
    pool = rot["cos_pool_mean"][layer]
    deg = lambda c: float(np.degrees(np.arccos(np.clip(c, -1, 1))))  # noqa: E731
    rows = []  # (label, kind, before, after)
    tgt = board["targets"][0]
    rows.append((tgt, "target", tb, ta))
    if donor_word:
        rows.append((donor_word, "donor", db, da))
    others = [(cands[i], "other", float(cos[i]), float(after[i])) for i in range(len(cands))
              if cands[i] != tgt and cands[i] != donor_word]
    others.sort(key=lambda r: -r[2])
    rows += others
    labels = [r[0] for r in rows]
    fig = base(mode, 420, margin=dict(l=100, r=20, t=40, b=44), showlegend=False)
    pd = deg(pool)
    fig.add_vline(x=pd, line=dict(color=theme.muted(mode), width=1.2, dash="dash"),
                  annotation_text=f"pool mean {pd:.2f}°", annotation_position="top",
                  annotation_font=dict(size=10, color=theme.muted(mode)))
    for lab, kind, b_, a_ in rows:
        c = theme.WORD[kind]
        bd, ad = deg(b_), deg(a_)
        emph = kind != "other"
        if abs(ad - bd) > 1e-6:
            fig.add_annotation(x=ad, y=lab, ax=bd, ay=lab, xref="x", yref="y", axref="x", ayref="y", text="",
                               showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2 if emph else 1,
                               arrowcolor=c if emph else theme.rgba(theme.GREY, 0.8))
        fig.add_trace(go.Scatter(x=[bd], y=[lab], mode="markers",
                                 marker=dict(size=11 if emph else 7, color="rgba(0,0,0,0)", line=dict(color=c, width=2)),
                                 hovertemplate=f"<b>{lab}</b> before: cos {b_:.4f} ({bd:.2f}°)<extra></extra>"))
        fig.add_trace(go.Scatter(x=[ad], y=[lab], mode="markers",
                                 marker=dict(size=11 if emph else 7, color=c),
                                 hovertemplate=f"<b>{lab}</b> after {arm}: cos {a_:.4f} ({ad:.2f}°)<extra></extra>"))
    allx = [deg(v) for r in rows for v in r[2:]]
    lo, hi = min(allx), max(allx)
    pad = max(0.3, 0.08 * (hi - lo))
    fig.update_xaxes(range=[lo - pad, hi + pad], title_text=f"angle to the hint “{board['hint']}” (degrees; smaller = nearer)",
                     ticksuffix="°")
    fig.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=labels,
                     tickvals=labels, ticktext=[f"<span style='color:{theme.WORD[r[1]]}'><b>{r[0]}</b></span>"
                                                if r[1] != "other" else r[0] for r in rows], tickfont=dict(size=11),
                     showgrid=True)
    return fig


def cos_table(board: dict, layer: int) -> list:
    """Rows for the before/after cosine table under every arm at one layer."""
    rot = board.get("rotation")
    if not rot:
        return []
    rows = []
    for a in theme.ARMS:
        if a not in rot["arms"]:
            continue
        arm = rot["arms"][a]
        ld = arm["ld"][layer]
        rows.append(dict(
            arm=theme.ARM_LABEL[a], key=a,
            target=f"{rot['cos_target_before'][layer]:.4f} → {arm['cos_target_after'][layer]:.4f}",
            donor=f"{rot['cos_donor_before'][layer]:.4f} → {arm['cos_donor_after'][layer]:.4f}",
            ld=f"{ld:+.2f}" if ld is not None else "—",
            removed=(f"{100 * (rot['ld_clean'] - ld) / (rot['ld_clean'] - rot['ld_corrupt']):.2f}%"
                     if ld is not None and rot["ld_clean"] != rot["ld_corrupt"] else "—"),
        ))
    return rows


def board_persistence(board: dict, mode: str = "light") -> go.Figure:
    rot = board.get("rotation") or {}
    pers = rot.get("persistence")
    if not pers:
        return theme.empty_figure("No persistence rows for this board.", mode, height=300)
    fig = base(mode, 300, hovermode="x unified")
    cols = [theme.GREEN, theme.SKY, theme.ORANGE]
    for i, (s, rec) in enumerate(sorted(pers.items(), key=lambda kv: int(kv[0]))):
        share = [None if c in (None, 0) else 100 * v / c for v, c in zip(rec["spread"], rec["spread_clean"])]
        fig.add_trace(go.Scatter(x=["rotated layer"] + rec["offsets"], y=[0] + share, mode="lines+markers",
                                 name=f"equalised at layer {s}", line=dict(color=cols[i % 3], width=2),
                                 customdata=[[s, None, None]] + [[lay, v, c] for lay, v, c in
                                                                zip(rec["layers"], rec["spread"], rec["spread_clean"])],
                                 hovertemplate="layer %{customdata[0]}: spread %{y:.0f}% of clean<extra></extra>"))
    fig.add_hline(y=100, line=dict(color=theme.muted(mode), width=1, dash="dot"),
                  annotation_text="clean spread", annotation_position="top left",
                  annotation_font=dict(size=10, color=theme.muted(mode)))
    fig.update_yaxes(title_text="SD of the cosines, % of clean", range=[-5, 130], ticksuffix="%")
    fig.update_xaxes(title_text="layers after the rotation", type="category")
    return fig


def board_cumulative(board: dict, mode: str = "light") -> go.Figure:
    rot = board.get("rotation") or {}
    cum = rot.get("cumulative")
    if not cum:
        return theme.empty_figure("No cumulative rows for this board.", mode, height=300)
    fig = base(mode, 300, barmode="group")
    starts = [f"from {s}" for s in cum["start"]]
    for a in theme.ARMS:
        vals = cum["arms"].get(a)
        if vals is None or (a == "displacement" and not cum.get("valid_control", True)):
            continue
        sh = _share_removed(rot["ld_clean"], rot["ld_corrupt"], vals)
        fig.add_trace(go.Bar(x=starts, y=sh, name=theme.ARM_LABEL[a], marker_color=theme.ARM[a],
                             hovertemplate="%{y:.2f}% removed<extra>" + a + "</extra>"))
    fig.update_yaxes(title_text="share of LD removed (%)", ticksuffix="%")
    fig.update_xaxes(title_text="re-imposed at every layer from")
    return fig


# --- aggregate -------------------------------------------------------------

def sweep_curves(agg: dict, peaks: Sequence[int], mode: str = "light", arms: Sequence[str] = theme.ARMS,
                 height: int = 400) -> go.Figure:
    rot = agg.get("rotation")
    if not rot:
        return theme.empty_figure("This model was not rotated.", mode, height=height)
    L = len(agg["layers"]) - 1
    x = list(range(L + 1))
    fig = base(mode, height, hovermode="x unified")
    for p in peaks or []:
        fig.add_vrect(x0=p - 0.5, x1=p + 0.5, fillcolor=theme.PEAK_BAND, line_width=0, layer="below")
    for a in arms:
        s = rot["sweep"].get(a)
        if not s:
            continue
        band(fig, x, clean_list(s["lo"]), clean_list(s["hi"]), theme.ARM[a], alpha=0.15)
        fig.add_trace(go.Scatter(x=x, y=clean_list(s["mean"]), mode="lines+markers", name=theme.ARM_LABEL[a],
                                 line=dict(color=theme.ARM[a], width=2.2 if a == "equalise" else 1.6, dash=theme.ARM_DASH[a]),
                                 marker=dict(size=4), hovertemplate="%{y:.2f}%<extra>" + a + "</extra>"))
    ow = rot.get("overwrite")
    if ow and ow.get("cand_all"):
        # Off until clicked in the legend: the overwrite reference reaches almost 60% in Qwen and would
        # flatten the equalise curve it is meant to be read against.
        fig.add_trace(go.Scatter(x=ow["layers"], y=ow["cand_all"], mode="markers", visible="legendonly",
                                 name="overwrite all candidate spans (click to toggle)",
                                 marker=dict(symbol="x", size=11, color=theme.ink(mode)),
                                 hovertemplate="overwrite reference %{y:.2f}%<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=theme.muted(mode), width=1))
    layer_axis(fig, L)
    fig.update_yaxes(title_text="share of LD removed (%)", ticksuffix="%")
    return fig


def dose_curves(aggs: dict, labels: dict, mode: str = "light") -> go.Figure:
    fig = base(mode, 360, hovermode="closest")
    for m, agg in aggs.items():
        rot = agg.get("rotation")
        if not rot or not rot.get("dose"):
            continue
        for j, (layer, d) in enumerate(sorted(rot["dose"].items(), key=lambda kv: int(kv[0]))):
            col = theme.MODEL.get(m, theme.GREY)
            fig.add_trace(go.Scatter(
                x=[0] + d["alpha"], y=[0] + d["mean"], mode="lines+markers",
                name=f"{labels.get(m, m)}, layer {layer} ({'peak 1' if j == 0 else 'peak 2'})",
                line=dict(color=col, width=2, dash="solid" if j == 0 else "dot"),
                error_y=dict(type="data", symmetric=False, array=[0] + [h - v for h, v in zip(d["hi"], d["mean"])],
                             arrayminus=[0] + [v - lo for lo, v in zip(d["lo"], d["mean"])], thickness=1, width=3),
                hovertemplate="α = %{x}: %{y:.2f}%<extra></extra>"))
    fig.update_xaxes(title_text="α (fraction of the way to the pool mean)", range=[-0.03, 1.05])
    fig.update_yaxes(title_text="share of LD removed (%)", ticksuffix="%")
    return fig


def cumulative_bars(agg: dict, mode: str = "light") -> go.Figure:
    rot = agg.get("rotation") or {}
    cum = rot.get("cumulative")
    if not cum:
        return theme.empty_figure("No cumulative run for this model.", mode, height=360)
    fig = base(mode, 360, barmode="group")
    xs = [f"from {s}" for s in cum["start"]]
    for a in ("equalise", "displacement"):
        if a == "displacement" and not cum.get("valid_control", True):
            continue
        rec = cum["arms"].get(a)
        if not rec:
            continue
        mean = clean_list(rec["mean"])
        err = None
        if rec.get("lo") and rec.get("hi"):
            err = dict(type="data", symmetric=False,
                       array=[None if (h is None or v is None) else h - v for h, v in zip(rec["hi"], mean)],
                       arrayminus=[None if (lo is None or v is None) else v - lo for lo, v in zip(rec["lo"], mean)])
        fig.add_trace(go.Bar(x=xs, y=mean, name=f"{theme.ARM_LABEL[a]}, every layer from ℓ", marker_color=theme.ARM[a],
                             error_y=err, hovertemplate="%{y:.2f}%<extra>cumulative " + a + "</extra>"))
        single = (cum.get("single") or {}).get(a)
        if single:
            fig.add_trace(go.Bar(x=xs, y=clean_list(single), name=f"{theme.ARM_LABEL[a]}, layer ℓ only",
                                 marker=dict(color=theme.rgba(theme.ARM[a], 0.35), line=dict(color=theme.ARM[a], width=1)),
                                 hovertemplate="%{y:.2f}%<extra>single-layer " + a + "</extra>"))
    fig.update_yaxes(title_text="share of LD removed (%)", ticksuffix="%")
    return fig


def persistence_curves(agg: dict, mode: str = "light") -> go.Figure:
    rot = agg.get("rotation") or {}
    pers = rot.get("persistence")
    if not pers:
        return theme.empty_figure("No persistence run for this model.", mode, height=340)
    fig = base(mode, 340, hovermode="x unified")
    cols = [theme.GREEN, theme.SKY, theme.ORANGE]
    for i, (s, rec) in enumerate(sorted(pers.items(), key=lambda kv: int(kv[0]))):
        fig.add_trace(go.Scatter(x=["rotated layer"] + rec["offsets"], y=[0] + [100 * v for v in rec["share"]], mode="lines+markers",
                                 name=f"equalised at layer {s}", line=dict(color=cols[i % 3], width=2),
                                 hovertemplate="%{y:.0f}% of clean spread<extra>layer " + str(s) + "</extra>"))
    fig.add_hline(y=100, line=dict(color=theme.muted(mode), width=1, dash="dot"))
    fig.update_yaxes(title_text="spread of the cosines, % of clean", range=[-5, 115], ticksuffix="%")
    fig.update_xaxes(title_text="layers after the single-layer rotation", type="category")
    return fig
