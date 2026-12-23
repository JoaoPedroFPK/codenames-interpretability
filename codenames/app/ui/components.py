"""Reusable layout pieces (no callbacks here)."""

from __future__ import annotations

import re

from typing import List, Optional, Sequence

import dash_mantine_components as dmc
import numpy as np
from dash import dcc, html

from . import text, theme


_DISPLAY = re.compile(r"\$\$(.+?)\$\$", re.S)


def md(source: str, **kw) -> dcc.Markdown:
    """Markdown with MathJax. Display math ($$...$$) is put on lines of its own,
    which is what the renderer needs to typeset it as a display block."""
    source = _DISPLAY.sub(lambda m: "\n\n$$\n" + m.group(1).strip() + "\n$$\n\n", source)
    return dcc.Markdown(source, mathjax=True, className="cn-md", **kw)


def explain(key: str, extra: Optional[str] = None) -> html.Div:
    """'What am I looking at?' line plus a collapsible 'How to read the numbers'."""
    what, how = text.PANEL[key]
    body = how + ("\n" + extra if extra else "")
    return html.Div([
        dmc.Text([html.B("What am I looking at? "), what], size="sm", c="dimmed", mb=4),
        dmc.Accordion(variant="subtle", chevronPosition="left", children=[
            dmc.AccordionItem(value="how", children=[
                dmc.AccordionControl(dmc.Text("How to read the numbers", size="sm", fw=500)),
                dmc.AccordionPanel(md(body)),
            ])
        ]),
    ], className="cn-explain")


def panel(title: str, key: Optional[str], body, extra: Optional[str] = None, right=None) -> dmc.Paper:
    head = dmc.Group([dmc.Title(title, order=4), right] if right is not None else [dmc.Title(title, order=4)],
                     justify="space-between", align="center", mb=4)
    children = [head]
    if key:
        children.append(explain(key, extra))
    children.append(body)
    return dmc.Paper(children, withBorder=True, radius="md", p="md", className="cn-panel")


def graph(id_, height: int, animate: bool = False, **kw) -> dcc.Graph:
    """A graph with a reserved height so the page never jumps while it loads."""
    return dcc.Graph(id=id_, config=theme.GRAPH_CONFIG, animate=animate,
                     style={"height": f"{height}px", "minHeight": f"{height}px"}, **kw)


def empty_state(message: str, hint: Optional[str] = None) -> dmc.Alert:
    return dmc.Alert(
        [dmc.Text(message, size="sm"), dmc.Text(hint, size="xs", c="dimmed", mt=4) if hint else None],
        title="Nothing to show here", color="gray", variant="light", radius="md",
    )


def legend_chip(colour: str, label: str, shape: str = "square") -> html.Span:
    style = {"background": colour, "width": "12px", "height": "12px", "display": "inline-block",
             "borderRadius": "50%" if shape == "circle" else "3px", "marginRight": "6px", "verticalAlign": "-1px"}
    return html.Span([html.Span(style=style), label], className="cn-chip")


def word_legend() -> html.Div:
    return html.Div([
        legend_chip(theme.WORD["hint"], "hint"),
        legend_chip(theme.WORD["target"], "human target"),
        legend_chip(theme.WORD["donor"], "donor's target"),
        legend_chip(theme.WORD["other"], "other candidate"),
        html.Span(["◆ ", "model's answer"], className="cn-chip"),
    ], className="cn-legend")


def tiles(board: dict, layer: int) -> html.Div:
    """Codenames-style tiles in prompt order, shaded by cosine at ``layer``."""
    cos = np.asarray(board["cosine"], dtype=float)[layer]
    cands = board["candidates"]
    centred = cos - cos.mean()
    span = float(np.max(np.abs(centred))) or 1.0
    order = np.argsort(-cos, kind="stable")
    rank = np.empty(len(cos), dtype=int)
    rank[order] = np.arange(1, len(cos) + 1)
    donor = (board.get("donor") or {}).get("target")
    out = []
    for i, w in enumerate(cands):
        t = max(0.0, centred[i] / span)  # 0 .. 1, only words above the mean are shaded
        classes = ["cn-tile"]
        if w in board["targets"]:
            classes.append("is-target")
        if donor and w == donor:
            classes.append("is-donor")
        badges = []
        if w == board.get("answer"):
            classes.append("is-answer")
            badges.append(html.Span("◆ model", className="cn-badge"))
        if w in board["targets"]:
            badges.append(html.Span("target", className="cn-badge cn-badge-target"))
        if donor and w == donor:
            badges.append(html.Span("donor", className="cn-badge cn-badge-donor"))
        out.append(html.Div([
            html.Div(f"#{rank[i]}", className="cn-tile-rank"),
            html.Div(w, className="cn-tile-word"),
            html.Div(badges, className="cn-tile-badges"),
        ], className=" ".join(classes), title=f"{w}: cosine {cos[i]:.4f}, rank {rank[i]} of {len(cands)}",
            style={"--shade": f"{t:.3f}"}))
    return html.Div(out, className="cn-tiles")


def token_spans(tokens: List[dict], mode_note: str = "") -> html.Div:
    """A prompt as role-coloured token chips."""
    out = []
    for tok in tokens:
        role = tok.get("role", "prefix")
        col = theme.ROLE.get(role)
        if role == "candidate" or role == "cand_other":
            col = theme.ROLE["cand_other"]
        if role == "answer":
            col = None
        style = {}
        if col:
            style = {"borderBottom": f"3px solid {col}", "background": theme.rgba(col, 0.14)}
        label = theme.ROLE_LABEL.get(role, role)
        t = tok["t"].replace("\n", "⏎ ")
        out.append(html.Span(t, className=f"cn-tok role-{role}", style=style, title=label))
    return html.Div(out, className="cn-prompt")


def stat(label: str, value, colour: Optional[str] = None) -> html.Div:
    return html.Div([
        html.Div(label, className="cn-stat-label"),
        html.Div(value, className="cn-stat-value", style={"color": colour} if colour else None),
    ], className="cn-stat")
