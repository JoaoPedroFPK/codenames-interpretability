"""Interactive toy illustrations for the method pages. Toy numbers only."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .. import theme
from .common import base

# --------------------------------------------------------------------------
# Proximity toy: angles, cosines and a shared (anisotropic) direction.
# --------------------------------------------------------------------------
TOY_WORDS = ["bond", "spring", "ghost", "point"]


def proximity_toy(angles: Sequence[float], aniso: float, mode: str = "light") -> go.Figure:
    """Four candidates at ``angles`` (degrees from the hint) plus a shared offset
    of size ``aniso`` added to every vector, hint included."""
    common = np.array([0.0, 1.0]) * aniso
    hint = np.array([1.0, 0.0]) + common
    vecs = [np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) + common for a in angles]
    cos = [float(v @ hint / (np.linalg.norm(v) * np.linalg.norm(hint))) for v in vecs]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.12,
                        subplot_titles=("vectors (the shared direction is added to all)", "cosine to the hint"))
    fig.update_layout(template=theme.template(mode), height=380, showlegend=False,
                      margin=dict(l=30, r=20, t=50, b=40))
    kinds = ["target", "other", "other", "donor"]
    for v, w, k in zip(vecs, TOY_WORDS, kinds):
        fig.add_trace(go.Scatter(x=[0, v[0]], y=[0, v[1]], mode="lines+markers+text", text=["", w],
                                 textposition="top center", line=dict(color=theme.WORD[k], width=2.5),
                                 marker=dict(size=[0, 9], color=theme.WORD[k]),
                                 hovertemplate=f"{w}: ({v[0]:.2f}, {v[1]:.2f})<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[0, hint[0]], y=[0, hint[1]], mode="lines+markers+text", text=["", "hint"],
                             textposition="bottom center", line=dict(color=theme.WORD["hint"], width=3.5),
                             marker=dict(size=[0, 11], color=theme.WORD["hint"], symbol="star"),
                             hoverinfo="skip"), row=1, col=1)
    if aniso > 0:
        fig.add_trace(go.Scatter(x=[0, 0], y=[0, aniso], mode="lines", line=dict(color=theme.muted(mode), width=1, dash="dot"),
                                 hoverinfo="skip"), row=1, col=1)
    lim = 1.2 + aniso
    fig.update_xaxes(range=[-1.2, 1.3], row=1, col=1, zeroline=True, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(range=[-0.6, lim], row=1, col=1)
    order = np.argsort(-np.array(cos))
    fig.add_trace(go.Bar(x=[cos[i] for i in order], y=[TOY_WORDS[i] for i in order], orientation="h",
                         marker_color=[theme.WORD[kinds[i]] for i in order],
                         hovertemplate="%{y}: cos %{x:.3f}<extra></extra>"), row=1, col=2)
    fig.update_xaxes(range=[-1, 1], row=1, col=2, title_text="cosine")
    fig.update_yaxes(autorange="reversed", row=1, col=2)
    for a in fig.layout.annotations:
        a.font = dict(size=12, color=theme.muted(mode))
    return fig


def proximity_toy_stats(angles: Sequence[float], aniso: float) -> Dict[str, float]:
    common = np.array([0.0, 1.0]) * aniso
    hint = np.array([1.0, 0.0]) + common
    vecs = [np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) + common for a in angles]
    cos = np.array([float(v @ hint / (np.linalg.norm(v) * np.linalg.norm(hint))) for v in vecs])
    allv = np.array([hint] + vecs)
    nv = allv / np.linalg.norm(allv, axis=1, keepdims=True)
    pair = nv @ nv.T
    iu = np.triu_indices(len(allv), 1)
    sd = float(pair[iu].std()) or 1e-9
    raw_margin = float(cos[0] - cos[1:].mean())
    return dict(top1=TOY_WORDS[int(np.argmax(cos))], raw_margin=raw_margin, std_margin=raw_margin / sd,
                mean_pair=float(pair[iu].mean()))


# --------------------------------------------------------------------------
# Rotation playground (3D): equalise vs the displacement-matched control.
# --------------------------------------------------------------------------
ROT_DEFAULT = dict(theta=[38.0, 52.0, 63.0, 71.0], phi=[20.0, 140.0, 230.0, 310.0], norm=[1.0, 0.9, 1.1, 0.95])
ROT_WORDS = ["bond", "spring", "ghost", "point"]
ROT_KINDS = ["target", "other", "other", "donor"]


def _sph(theta, phi, r):
    t, p = np.radians(theta), np.radians(phi)
    return np.array([r * np.sin(t) * np.cos(p), r * np.sin(t) * np.sin(p), r * np.cos(t)])


def rotation_toy_state(theta: Sequence[float], phi: Sequence[float], norm: Sequence[float], alpha: float) -> List[dict]:
    """Per candidate: before, equalised and displaced vectors, cosines and distances.

    The hint lies on the z axis. Equalise moves each candidate along its
    meridian to the cosine (1-α)·cos + α·mean(cos), norm kept. The control
    moves it the same distance along its circle of latitude (around the hint
    axis), which keeps both the norm and the cosine, exactly as the paper's
    control moves along a direction orthogonal to the hint."""
    c = np.cos(np.radians(np.asarray(theta, dtype=float)))
    target_c = (1 - alpha) * c + alpha * c.mean()
    out = []
    for i in range(len(theta)):
        v = _sph(theta[i], phi[i], norm[i])
        th2 = float(np.degrees(np.arccos(np.clip(target_c[i], -1, 1))))
        ve = _sph(th2, phi[i], norm[i])
        d = float(np.linalg.norm(ve - v))
        rho = norm[i] * np.sin(np.radians(theta[i]))
        dphi = 0.0 if rho < 1e-9 else float(np.degrees(2 * np.arcsin(min(1.0, d / (2 * rho)))))
        vd = _sph(theta[i], phi[i] + dphi, norm[i])
        out.append(dict(word=ROT_WORDS[i], kind=ROT_KINDS[i], v=v, eq=ve, disp=vd, cos=float(c[i]),
                        cos_eq=float(target_c[i]), cos_disp=float(vd[2] / norm[i]), d_eq=d,
                        d_disp=float(np.linalg.norm(vd - v)), theta_eq=th2, dphi=dphi))
    return out


def rotation_toy(theta, phi, norm, alpha: float, show: Sequence[str] = ("equalise", "displacement"),
                 mode: str = "light") -> go.Figure:
    st = rotation_toy_state(theta, phi, norm, alpha)
    fig = go.Figure()
    fig.update_layout(template=theme.template(mode), height=520, margin=dict(l=0, r=0, t=10, b=0),
                      legend=dict(orientation="h", y=0.02, x=0.02, yanchor="bottom"))
    # equal-cosine cone at the pool mean
    cm = float(np.mean([s["cos"] for s in st]))
    th = np.arccos(cm)
    ph = np.linspace(0, 2 * np.pi, 60)
    rr = np.linspace(0, 1.15, 8)
    P, R = np.meshgrid(ph, rr)
    fig.add_trace(go.Surface(x=R * np.sin(th) * np.cos(P), y=R * np.sin(th) * np.sin(P), z=R * np.cos(th) * np.ones_like(P),
                             opacity=0.18, showscale=False, colorscale=[[0, theme.GREEN], [1, theme.GREEN]],
                             hoverinfo="skip", name="equal-cosine cone", showlegend=True))
    fig.add_trace(go.Scatter3d(x=[0, 0], y=[0, 0], z=[0, 1.3], mode="lines+text", text=["", "hint"],
                               line=dict(color=theme.WORD["hint"], width=8), name="hint", hoverinfo="skip"))
    for s in st:
        col = theme.WORD[s["kind"]]
        v = s["v"]
        fig.add_trace(go.Scatter3d(x=[0, v[0]], y=[0, v[1]], z=[0, v[2]], mode="lines+markers+text",
                                   text=["", s["word"]], line=dict(color=col, width=5), marker=dict(size=[0, 4], color=col),
                                   name=s["word"], legendgroup=s["word"],
                                   hovertemplate=f"{s['word']} before: cos {s['cos']:.3f}<extra></extra>"))
        if "equalise" in show:
            e = s["eq"]
            fig.add_trace(go.Scatter3d(x=[v[0], e[0]], y=[v[1], e[1]], z=[v[2], e[2]], mode="lines+markers",
                                       line=dict(color=theme.ARM["equalise"], width=6),
                                       marker=dict(size=[0, 6], color=theme.ARM["equalise"], symbol="diamond"),
                                       showlegend=False, legendgroup=s["word"],
                                       hovertemplate=f"{s['word']} equalised: cos {s['cos_eq']:.3f}, moved {s['d_eq']:.3f}<extra></extra>"))
        if "displacement" in show:
            d = s["disp"]
            arc = [_sph(np.degrees(np.arccos(v[2] / np.linalg.norm(v))), np.degrees(np.arctan2(v[1], v[0])) + t * s["dphi"],
                        np.linalg.norm(v)) for t in np.linspace(0, 1, 12)]
            arc = np.array(arc)
            fig.add_trace(go.Scatter3d(x=arc[:, 0], y=arc[:, 1], z=arc[:, 2], mode="lines",
                                       line=dict(color=theme.ARM["displacement"], width=5, dash="dash"),
                                       showlegend=False, legendgroup=s["word"], hoverinfo="skip"))
            fig.add_trace(go.Scatter3d(x=[d[0]], y=[d[1]], z=[d[2]], mode="markers",
                                       marker=dict(size=5, color=theme.ARM["displacement"], symbol="square"),
                                       showlegend=False, legendgroup=s["word"],
                                       hovertemplate=f"{s['word']} control: cos {s['cos_disp']:.3f}, moved {s['d_disp']:.3f}<extra></extra>"))
    ax = dict(range=[-1.2, 1.2], showbackground=False, gridcolor=theme._GRID[mode], zerolinecolor=theme._AXIS[mode],
              showticklabels=False, title="")
    fig.update_layout(scene=dict(xaxis=ax, yaxis=ax, zaxis=dict(ax, range=[-0.2, 1.35]), aspectmode="cube",
                                 camera=dict(eye=dict(x=1.05, y=0.95, z=0.55)), domain=dict(x=[0, 1], y=[0, 1])),
                      uirevision="rotation-toy")
    return fig


# --------------------------------------------------------------------------
# Patching toy: where the hint's information sits, layer by layer.
# --------------------------------------------------------------------------
PATCH_TOY_POS = ["hint", "cand_target", "cand_donor", "p_read"]


def patching_toy_grid(handover: int, n_layers: int = 12, cand_share: float = 0.1) -> np.ndarray:
    """Share of the answer-relevant difference carried at each position and layer."""
    x = np.arange(n_layers + 1)
    move = 1 / (1 + np.exp(-(x - handover) / 0.7))
    hint = 1 - move
    pread = move
    cand = cand_share * np.exp(-((x - handover) / 1.5) ** 2)
    return np.stack([hint * (1 - cand), cand, cand * 0.6, pread])


def patching_toy(handover: int, role: str, layer: int, cand_share: float = 0.1, mode: str = "light",
                 n_layers: int = 12) -> go.Figure:
    g = patching_toy_grid(handover, n_layers, cand_share)
    fig = base(mode, 300, margin=dict(l=180, r=20, t=30, b=44))
    labels = [theme.ROLE_LABEL[r] for r in PATCH_TOY_POS]
    fig.add_trace(go.Heatmap(z=g, x=list(range(n_layers + 1)), y=labels, zmin=-1, zmax=1, colorscale=theme.EFFECT_SCALE,
                             hovertemplate="%{y}, layer %{x}: carries %{z:.2f} of LD<extra></extra>", xgap=2, ygap=2,
                             colorbar=dict(thickness=10, title=dict(text="e", side="right"))))
    i = PATCH_TOY_POS.index(role)
    fig.add_shape(type="rect", x0=layer - 0.5, x1=layer + 0.5, y0=i - 0.5, y1=i + 0.5,
                  line=dict(color=theme.ink(mode), width=3))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="layer (toy model)", dtick=1)
    return fig


def patching_toy_numbers(handover: int, role: str, layer: int, cand_share: float = 0.1,
                         ld_clean: float = 10.0, ld_corrupt: float = -7.0, n_layers: int = 12) -> Dict[str, float]:
    g = patching_toy_grid(handover, n_layers, cand_share)
    e = float(g[PATCH_TOY_POS.index(role), layer])
    patched = ld_corrupt + e * (ld_clean - ld_corrupt)
    return dict(e=e, ld_clean=ld_clean, ld_corrupt=ld_corrupt, ld_patched=patched)


# --------------------------------------------------------------------------
# Lens toy: reading an intermediate state with the final unembedding.
# --------------------------------------------------------------------------
LENS_VOCAB = [("bond", 75, True), ("spring", 115, True), ("ghost", 160, True), ("point", 200, True),
              ('"', 330, False), ("the", 300, False), ("is", 15, False)]


def lens_toy_logits(t: float, drift: float = 50.0) -> Dict[str, np.ndarray]:
    """State at toy depth t in [0, 1]. It turns from a formatting direction
    toward 'bond'; early layers also live in a basis rotated by ``drift``·(1-t)
    degrees, which the final unembedding does not undo (the raw lens) and a
    learned per-layer map does (the tuned lens)."""
    target_ang = 75.0
    fmt_ang = 320.0
    ang = fmt_ang + (target_ang + 360 - fmt_ang) * min(1.0, max(0.0, (t - 0.25) / 0.6))
    strength = 0.6 + 2.4 * t
    rot = drift * (1 - t)
    h_true = strength * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    R = np.array([[np.cos(np.radians(rot)), -np.sin(np.radians(rot))], [np.sin(np.radians(rot)), np.cos(np.radians(rot))]])
    h_obs = R @ h_true
    U = np.array([[np.cos(np.radians(a)), np.sin(np.radians(a))] for _, a, _ in LENS_VOCAB])
    return dict(raw=U @ h_obs, tuned=U @ h_true)


def lens_toy(t: float, drift: float, mode: str = "light") -> go.Figure:
    lg = lens_toy_logits(t, drift)
    words = [w for w, _, _ in LENS_VOCAB]
    is_cand = [c for _, _, c in LENS_VOCAB]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("full vocabulary", "restricted to the board's candidates"),
                        horizontal_spacing=0.14)
    fig.update_layout(template=theme.template(mode), height=330, barmode="group", margin=dict(l=60, r=20, t=50, b=40),
                      legend=dict(orientation="h", y=1.15))
    for kind, col in (("raw", theme.GREEN), ("tuned", theme.SKY)):
        fig.add_trace(go.Bar(x=words, y=lg[kind], name=f"{kind} lens", marker_color=col,
                             hovertemplate="%{x}: logit %{y:.2f}<extra>" + kind + "</extra>"), row=1, col=1)
        cw = [w for w, c in zip(words, is_cand) if c]
        cv = np.array([v for v, c in zip(lg[kind], is_cand) if c])
        p = np.exp(cv - cv.max())
        p /= p.sum()
        fig.add_trace(go.Bar(x=cw, y=p, name=f"{kind} lens", marker_color=col, showlegend=False,
                             hovertemplate="%{x}: p over board %{y:.3f}<extra>" + kind + "</extra>"), row=1, col=2)
    fig.update_yaxes(title_text="logit", row=1, col=1)
    fig.update_yaxes(title_text="probability over candidates", range=[0, 1], row=1, col=2)
    for a in fig.layout.annotations:
        a.font = dict(size=12, color=theme.muted(mode))
    return fig


# --------------------------------------------------------------------------
# Overview: the pipeline as one diagram.
# --------------------------------------------------------------------------

def pipeline_diagram(mode: str = "light") -> go.Figure:
    ink, muted = theme.ink(mode), theme.muted(mode)
    fig = base(mode, 430, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    fill = "#F6F7F9" if mode == "light" else "#24272C"

    def box(x0, y0, x1, y1, title, body, accent):
        fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color=accent, width=2),
                      fillcolor=fill, layer="below")
        fig.add_annotation(x=(x0 + x1) / 2, y=y1 - 0.06, text=f"<b>{title}</b>", showarrow=False,
                           font=dict(size=13, color=ink), yanchor="top")
        fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2 - 0.05, text=body, showarrow=False,
                           font=dict(size=11, color=muted), align="center")

    def arrow(x0, y0, x1, y1):
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                           arrowhead=3, arrowsize=1.2, arrowwidth=1.5, arrowcolor=muted, text="")

    box(0.0, 1.55, 1.7, 2.35, "1 · One turn", "hint <i>james</i>, 11–21 board words<br>human target <i>bond</i>",
        theme.WORD["hint"])
    box(2.1, 1.55, 3.9, 2.35, "2 · Prompt", "alphabetical list in the chat template;<br>the model's own answer is fed back",
        muted)
    box(4.3, 1.55, 6.1, 2.35, "3 · Forward pass", "a residual state per token<br>at every layer ℓ = 0 … L", muted)
    arrow(1.7, 1.95, 2.1, 1.95)
    arrow(3.9, 1.95, 4.3, 1.95)
    w, gap, y0, y1 = 1.42, 0.12, 0.05, 1.15
    xs = [0.0 + i * (w + gap) for i in range(4)]
    labels = [
        ("Proximity", "cosine of the mean-pooled<br>hint and candidate spans<br>→ <b>g(ℓ)</b>: nearest is a target", theme.WORD["target"]),
        ("Lens at p_read", "unembed the state at the<br>position before the answer<br>→ <b>L(ℓ)</b>: target read first", theme.MODEL["llama"]),
        ("Patching", "copy one clean (ℓ, role) state<br>into the donor-hint run<br>→ <b>e(ℓ, role)</b>: share of LD", theme.ROLE["p_read"]),
        ("Rotation", "equalise the cosines at ℓ,<br>vs a same-size control<br>→ <b>% of LD removed</b>", theme.ARM["equalise"]),
    ]
    for x, (t, b, c) in zip(xs, labels):
        box(x, y0, x + w, y1, t, b, c)
        arrow(5.2, 1.55, x + w / 2, y1)
    fig.add_annotation(x=6.15, y=0.6, text="<i>question:</i><br>does a similarity<br>peak mark when<br>the model has<br>its answer, and<br>does it use it?",
                       showarrow=False, font=dict(size=11, color=muted), xanchor="left", align="left")
    fig.update_xaxes(visible=False, range=[-0.05, 7.2])
    fig.update_yaxes(visible=False, range=[0, 2.4])
    return fig
