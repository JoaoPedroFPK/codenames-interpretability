"""The workbench's one colour encoding, and the Plotly templates that carry it.

Every figure and every tile takes its colours from this module, so a word, a
patching role or a rotation arm has the same colour on every page. The palette
is Okabe-Ito (colour-blind safe); where two families share a hue (a role and an
arm), they never appear in the same chart, and arms also differ by dash style.

Encodings:

* Words on the board: hint (reddish purple), the human target (blue), the
  donor's target (vermillion), every other candidate (grey). The model's answer
  is marked by shape (a ring / a "model" badge), never by a colour of its own,
  so "target and answer agree" reads as one tile with both marks.
* Patching roles: the hint span keeps the hint colour, the two candidate spans
  keep the target and donor colours, p_read is bluish green, the last prompt
  token orange, the generated tokens before the answer sky blue, the whole
  generated span ink. Roles patched only in the removing direction are greys.
* Rotation arms: equalise bluish green (green means "intervention" in the
  explainer series), the displacement-matched control grey, swap orange,
  hold-target sky blue.
* Models (Results page only): rose, ochre, navy (Paul Tol high-contrast).
* Continuous values: cosine uses cividis (sequential, CVD safe); patching
  effects use a diverging purple-orange scale centred on zero.
"""

from __future__ import annotations

import copy
from typing import Dict

import plotly.graph_objects as go
import plotly.io as pio

# --- Okabe-Ito ------------------------------------------------------------
BLACK = "#000000"
ORANGE = "#E69F00"
SKY = "#56B4E9"
GREEN = "#009E73"
YELLOW = "#F0E442"
BLUE = "#0072B2"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#9AA0A6"

WORD = {
    "hint": PURPLE,
    "target": BLUE,
    "donor": VERMILLION,
    "other": GREY,
}
WORD_LABEL = {
    "hint": "hint",
    "target": "human target",
    "donor": "donor's target",
    "other": "other candidate",
}

# Patching roles. Keys are the role names used in the data.
ROLE = {
    "hint": PURPLE,
    "cand_target": BLUE,
    "cand_donor": VERMILLION,
    "p_read": GREEN,
    "final": ORANGE,
    "scaffold": SKY,
    "generation": "#4D4D4D",
    # removing-direction-only roles (Mistral untested-positions grid)
    "cand_all": "#7F7F7F",
    "cand_other": "#B0B0B0",
    "post_hint": "#8C8C8C",
    "list_scaffold": "#A6A6A6",
    "question": "#6E6E6E",
    "question_tail": "#5E5E5E",
    "list_end": "#C4C4C4",
    "prefix": "#D0D0D0",
}
ROLE_LABEL = {
    "hint": "hint tokens",
    "cand_target": "target's candidate span",
    "cand_donor": "donor's candidate span",
    "p_read": "p_read alone",
    "final": "last prompt token",
    "scaffold": "generated tokens before p_read",
    "generation": "whole generated span",
    "cand_all": "all candidate spans",
    "cand_other": "other candidate spans",
    "post_hint": "tokens after the hint",
    "list_scaffold": "list scaffolding",
    "question": "question tokens",
    "question_tail": "end of the question",
    "list_end": "end of the list",
    "prefix": "instruction prefix (not patched)",
}
# The seven roles patched in both directions, in the paper's order.
MAIN_ROLES = ["hint", "cand_target", "cand_donor", "final", "p_read", "scaffold", "generation"]

ARM = {
    "equalise": GREEN,
    "displacement": "#7F7F7F",
    "swap": ORANGE,
    "hold_target": SKY,
}
ARM_DASH = {"equalise": "solid", "displacement": "dash", "swap": "dot", "hold_target": "dashdot"}
ARM_LABEL = {
    "equalise": "equalise",
    "displacement": "displacement-matched control",
    "swap": "swap target and donor",
    "hold_target": "hold target (flatten the others)",
}
ARMS = ["equalise", "displacement", "swap", "hold_target"]

MODEL = {"mistral": "#BB5566", "qwen": "#DDAA33", "llama": "#004488", "random_qwen": GREY}
MODEL_DASH = {"mistral": "solid", "qwen": "solid", "llama": "solid", "random_qwen": "dash"}

LENS = {"raw": None, "tuned": None}  # lenses take the model colour; tuned is dashed
LENS_DASH = {"raw": "solid", "tuned": "dash"}

NULL = "#B8B8B8"          # null levels, random-position baselines, bands
PEAK_BAND = "rgba(150,150,150,0.13)"

COSINE_SCALE = "Cividis"
EFFECT_SCALE = [
    [0.0, "#5E3C99"], [0.25, "#B2ABD2"], [0.5, "#F7F7F7"], [0.75, "#FDB863"], [1.0, "#E66101"],
]


def rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# --- Plotly templates -------------------------------------------------------
_FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

_INK = {"light": "#1F2328", "dark": "#E6E6E6"}
_MUTED = {"light": "#5F6670", "dark": "#A8ADB4"}
_GRID = {"light": "#ECEEF1", "dark": "#2E3238"}
_AXIS = {"light": "#C9CDD2", "dark": "#4A4F57"}
_HOVER_BG = {"light": "#FFFFFF", "dark": "#25282D"}
INK = _INK
MUTED = _MUTED


def _template(mode: str) -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family=_FONT, size=13, color=_INK[mode]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=[BLUE, VERMILLION, GREEN, ORANGE, SKY, PURPLE, "#4D4D4D"],
        margin=dict(l=56, r=20, t=40, b=48),
        hoverlabel=dict(bgcolor=_HOVER_BG[mode], font=dict(family=_FONT, size=12, color=_INK[mode]),
                        bordercolor=_AXIS[mode]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=12, color=_MUTED[mode]), bgcolor="rgba(0,0,0,0)"),
        title=dict(font=dict(size=14, color=_INK[mode]), x=0, xanchor="left", y=0.98),
        xaxis=dict(gridcolor=_GRID[mode], linecolor=_AXIS[mode], zerolinecolor=_AXIS[mode],
                   tickfont=dict(color=_MUTED[mode]), title=dict(font=dict(color=_MUTED[mode], size=12)),
                   showline=True, ticks="outside", tickcolor=_AXIS[mode]),
        yaxis=dict(gridcolor=_GRID[mode], linecolor=_AXIS[mode], zerolinecolor=_AXIS[mode],
                   tickfont=dict(color=_MUTED[mode]), title=dict(font=dict(color=_MUTED[mode], size=12)),
                   showline=False),
        hovermode="closest",
        separators=".,",
    )
    return t


TEMPLATES: Dict[str, go.layout.Template] = {"light": _template("light"), "dark": _template("dark")}
pio.templates["cn_light"] = TEMPLATES["light"]
pio.templates["cn_dark"] = TEMPLATES["dark"]


def template(mode: str = "light") -> str:
    return "cn_dark" if mode == "dark" else "cn_light"


def ink(mode: str) -> str:
    return _INK["dark" if mode == "dark" else "light"]


def muted(mode: str) -> str:
    return _MUTED["dark" if mode == "dark" else "light"]


def gen_colour(mode: str) -> str:
    """The 'whole generated span' role is ink, which flips with the theme."""
    return "#D0D0D0" if mode == "dark" else "#4D4D4D"


def role_colour(role: str, mode: str = "light") -> str:
    if role == "generation":
        return gen_colour(mode)
    return ROLE.get(role, GREY)


GRAPH_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "svg", "scale": 1},
    "responsive": True,
}


def empty_figure(message: str, mode: str = "light", height: int = 260) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(template=template(mode), height=height,
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      annotations=[dict(text=message, showarrow=False, x=0.5, y=0.5, xref="paper",
                                        yref="paper", font=dict(color=muted(mode), size=13))])
    return fig


def copy_template(mode: str) -> go.layout.Template:
    return copy.deepcopy(TEMPLATES[mode])
