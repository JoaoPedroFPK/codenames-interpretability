"""Board workbench: one real board, every method, one shared layer control."""

from __future__ import annotations

import random
from typing import List, Optional

import dash
import dash_mantine_components as dmc
from dash import Input, Output, State, ctx, dcc, html, no_update

from .. import components as C
from .. import data, text, theme
from ..figures import lens as F_lens
from ..figures import patching as F_patch
from ..figures import proximity as F_prox
from ..figures import rotation as F_rot

TABS = ["proximity", "geometry", "lens", "patching", "rotation"]
HAS_OPTIONS = [
    {"value": "vectors", "label": "2D vectors"},
    {"value": "lens", "label": "lens"},
    {"value": "patching", "label": "patching"},
    {"value": "rotation", "label": "rotation"},
]
MAX_OPTIONS = 1500


# ---------------------------------------------------------------- helpers
def _int(v, default=None):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def default_model(params: dict) -> str:
    keys = data.model_keys()
    m = params.get("model")
    return m if m in keys else keys[0]


def _has_board(model: str, row_id) -> bool:
    r = data.index_row(row_id) if row_id is not None else None
    return bool(r and r["models"].get(model, {}).get("has", {}).get("board"))


def default_board(model: str, params: dict) -> int:
    rid = _int(params.get("board"))
    if _has_board(model, rid):
        return rid
    idx = data.board_index()
    for b in idx:
        h = b["models"].get(model, {}).get("has", {})
        if h.get("board") and h.get("patching") and h.get("rotation") and h.get("lens"):
            return int(b["row_id"])
    for b in idx:
        if b["models"].get(model, {}).get("has", {}).get("board"):
            return int(b["row_id"])
    return int(idx[0]["row_id"])


def slider_marks(info: dict) -> List[dict]:
    L = info["n_layers"]
    p1, p2 = info["peaks"]
    marks = {0: "0", p1: "peak 1", p2: "peak 2", L: str(L)}
    tr = info.get("trough")
    if tr is not None and tr not in marks:
        marks[tr] = "trough"
    return [{"value": k, "label": v} for k, v in sorted(marks.items())]


def stage_label(info: dict, layer: int) -> str:
    L = info["n_layers"]
    p1, p2 = info["peaks"]
    if layer == 0:
        return "embedding output"
    if layer == L:
        return "output layer"
    if layer == p1:
        return "first similarity peak"
    if layer == p2:
        return "second similarity peak"
    if layer == info.get("trough"):
        return "trough"
    if layer < p1:
        return "before the first peak"
    if layer < p2:
        return "between the peaks"
    return "after the second peak"


def board_label(b: dict) -> str:
    return f"{b['hint']} → {', '.join(b['targets'])}   ·  {b['n_candidates']} words  ·  #{b['row_id']}"


def filter_boards(model: str, correct: str, has: List[str], word: str) -> List[dict]:
    word = (word or "").strip().lower()
    out = []
    for b in data.board_index():
        mi = b["models"].get(model)
        if mi is None or not mi["has"].get("board"):
            continue
        if correct == "correct" and mi.get("correct") is not True:
            continue
        if correct == "incorrect" and mi.get("correct") is not False:
            continue
        if any(not mi["has"].get(h) for h in (has or [])):
            continue
        if word and word not in b["hint"].lower() and not any(word in c.lower() for c in b["candidates"]):
            continue
        out.append(b)
    return out


def _ctx(model, row_id):
    rid = _int(row_id)
    if model is None or rid is None:
        return None, None
    try:
        info = data.model_info(model)
    except KeyError:
        return None, None
    return info, data.board(model, rid)


def _pct0(x: float) -> str:
    """A share as a whole percent, without a negative zero."""
    v = round(100 * x)
    return f"{0 if v == 0 else v}%"


def _layer(info, layer):
    L = info["n_layers"]
    lay = _int(layer, info["peaks"][0])
    return max(0, min(L, lay))


def sample_note(model: str, method: str) -> str:
    s = data.manifest().get("samples", {})
    if method == "patching":
        n = s.get("patching", {}).get(model)
        return (f"Patching ran on a random draw of 1,500 turns ({n:,} paired for this model)." if n
                else "This model was not patched.")
    if method == "rotation":
        n = s.get("rotation", {}).get(model)
        return (f"The rotation ran on {n:,} turns of the patching draw." if n
                else "This model was not rotated.")
    if method == "vectors":
        return f"Full vectors were stored for a {s.get('vectors', 100)}-board canonical subsample."
    if method == "lens":
        return "The lens needs a parseable answer: turns where the model named no board word have no p_read."
    return ""


# ---------------------------------------------------------------- layout
def layout(params: dict):
    model = default_model(params)
    info = data.model_info(model)
    row_id = default_board(model, params)
    layer = max(0, min(info["n_layers"], _int(params.get("layer"), info["peaks"][0])))
    tab = params.get("tab") if params.get("tab") in TABS else "proximity"
    models = [{"value": m["key"], "label": m["short"]} for m in data.manifest()["models"]]

    selector = dmc.Paper([
        dmc.Grid([
            dmc.GridCol(dmc.Stack([
                dmc.Text("Model", size="xs", c="dimmed", fw=500),
                dmc.SegmentedControl(id="wb-model", data=models, value=model, fullWidth=True),
            ], gap=4), span={"base": 12, "md": 3}),
            dmc.GridCol(dmc.Select(id="wb-board", label="Board (search by hint or target)", searchable=True,
                                   value=str(row_id), data=[], limit=60, maxDropdownHeight=360,
                                   nothingFoundMessage="No board matches", allowDeselect=False,
                                   comboboxProps={"withinPortal": True}),
                        span={"base": 12, "md": 5}),
            dmc.GridCol(dmc.Stack([
                dmc.Text(" ", size="xs"),
                dmc.Button("Random interesting board", id="wb-random", variant="light", fullWidth=True),
            ], gap=4), span={"base": 12, "md": 4}),
        ], gutter="md", align="flex-end"),
        dmc.Grid([
            dmc.GridCol(dmc.TextInput(id="wb-word", label="Board contains the word", placeholder="e.g. bond",
                                      debounce=300, size="xs"), span={"base": 12, "sm": 4, "md": 3}),
            dmc.GridCol(dmc.Stack([
                dmc.Text("Model's answer", size="xs", fw=500),
                dmc.SegmentedControl(id="wb-correct", size="xs", value="all",
                                     data=[{"value": "all", "label": "all"}, {"value": "correct", "label": "a target"},
                                           {"value": "incorrect", "label": "not a target"}]),
            ], gap=2), span={"base": 12, "sm": 8, "md": 4}),
            dmc.GridCol(dmc.MultiSelect(id="wb-has", label="Must have data for", data=HAS_OPTIONS, value=[],
                                        size="xs", clearable=True), span={"base": 12, "md": 3}),
            dmc.GridCol(dmc.Text(id="wb-count", size="xs", c="dimmed"), span={"base": 12, "md": 2}),
        ], gutter="md", align="flex-end", mt="xs"),
        dmc.Text(id="wb-random-note", size="xs", c="dimmed", mt=4),
    ], withBorder=True, p="md", radius="md", mb="md")

    board_section = dmc.Grid([
        dmc.GridCol(dmc.Paper([
            dmc.Group([dmc.Title("The board", order=4), dmc.Text(id="wb-tiles-caption", size="sm", c="dimmed")],
                      justify="space-between"),
            C.explain("tiles"),
            html.Div(id="wb-tiles"),
            C.word_legend(),
        ], withBorder=True, p="md", radius="md", className="cn-panel"), span={"base": 12, "lg": 8}),
        dmc.GridCol(dmc.Paper(html.Div(id="wb-facts"), withBorder=True, p="md", radius="md", className="cn-panel"),
                    span={"base": 12, "lg": 4}),
    ], gutter="md")

    layerbar = html.Div(dmc.Group([
        dmc.Group([
            dmc.Button("▶ play", id="wb-play", size="xs", variant="filled", w=84),
            dmc.ActionIcon("◀", id="wb-prev", variant="default", size="lg", **{"aria-label": "previous layer"}),
            dmc.ActionIcon("▶", id="wb-next", variant="default", size="lg", **{"aria-label": "next layer"}),
        ], gap=6, wrap="nowrap"),
        html.Div(dmc.Slider(id="wb-layer", min=0, max=info["n_layers"], step=1, value=layer,
                            marks=slider_marks(info), updatemode="drag", label=None, size="md"),
                 style={"flex": 1, "padding": "0 14px"}),
        html.Div([dmc.Text(id="wb-layer-num", fw=700, size="lg"), dmc.Text(id="wb-layer-stage", size="xs", c="dimmed")],
                 className="cn-layer-readout"),
    ], wrap="nowrap", align="center", gap="md"), className="cn-layerbar")

    def tab_(value, label):
        return dmc.TabsTab(label, value=value)

    prox = dmc.Stack([
        dmc.Grid([
            dmc.GridCol(C.panel("Cosine to the hint at this layer", "bar", C.graph("wb-bar", 470)),
                        span={"base": 12, "md": 5}),
            dmc.GridCol(C.panel("Every candidate at every layer", "heatmap", C.graph("wb-heat", 470),
                                right=dmc.SegmentedControl(id="wb-heat-mode", size="xs", value="centred",
                                                           data=[{"value": "centred", "label": "centred"},
                                                                 {"value": "raw", "label": "raw cosine"}])),
                        span={"base": 12, "md": 7}),
        ], gutter="md"),
        C.panel("The target's rank across depth", "rank", C.graph("wb-rank", 430)),
    ], gap="md")

    geom = dmc.Grid([
        dmc.GridCol(C.panel("Angles to the hint (exact, every board)", "angles", C.graph("wb-angles", 470),
                            right=dmc.SegmentedControl(id="wb-angle-zoom", size="xs", value="zoom",
                                                       data=[{"value": "zoom", "label": "zoomed"},
                                                             {"value": "full", "label": "from the hint"}])),
                    span={"base": 12, "md": 6}),
        dmc.GridCol(C.panel("2D map of the states", "projection",
                            html.Div([html.Div(id="wb-proj-note"), html.Div(C.graph("wb-proj", 470), id="wb-proj-wrap")])),
                    span={"base": 12, "md": 6}),
    ], gutter="md")

    lensp = html.Div([
        html.Div(id="wb-lens-note"),
        html.Div(dmc.Grid([
            dmc.GridCol(C.panel("The target at the output position", "lens_rank", C.graph("wb-lens-rank", 440)),
                        span={"base": 12, "md": 7}),
            dmc.GridCol(C.panel("Cosine ranking vs lens ranking at this layer", "lens_slope",
                                C.graph("wb-lens-slope", 470),
                                right=dmc.SegmentedControl(id="wb-lens-kind", size="xs", value="raw",
                                                           data=[{"value": "raw", "label": "raw"},
                                                                 {"value": "tuned", "label": "tuned"}])),
                        span={"base": 12, "md": 5}),
        ], gutter="md"), id="wb-lens-wrap"),
    ])

    patchp = html.Div([
        html.Div(id="wb-patch-note"),
        html.Div(dmc.Stack([
            C.panel("Clean and counterfactual prompts", "prompt", html.Div(id="wb-patch-prompt")),
            dmc.Group([
                dmc.Text("Direction", size="sm", fw=500),
                dmc.SegmentedControl(id="wb-patch-dir", value="denoise", data=[
                    {"value": "denoise", "label": "restore (clean → corrupted run)"},
                    {"value": "noise", "label": "remove (corrupted → clean run)"}]),
            ]),
            dmc.Grid([
                dmc.GridCol(C.panel("This turn: role × layer", "grid", C.graph("wb-patch-grid", 360)),
                            span={"base": 12, "md": 7}),
                dmc.GridCol(C.panel("How e is computed here", "ld", html.Div([
                    dmc.Select(id="wb-patch-role", label="Role", value="p_read", size="xs",
                               data=[{"value": r, "label": theme.ROLE_LABEL[r]} for r in theme.MAIN_ROLES],
                               allowDeselect=False),
                    C.graph("wb-patch-ld", 190),
                    html.Div(id="wb-patch-formula", className="cn-formula"),
                ])), span={"base": 12, "md": 5}),
            ], gutter="md"),
            C.panel("This turn against the mean", "curves", html.Div([
                dmc.MultiSelect(id="wb-patch-roles", size="xs", value=["hint", "cand_target", "p_read"],
                                data=[{"value": r, "label": theme.ROLE_LABEL[r]} for r in theme.MAIN_ROLES],
                                label="Roles to show"),
                C.graph("wb-patch-curves", 360),
            ])),
        ], gap="md"), id="wb-patch-wrap"),
    ])

    rotp = html.Div([
        html.Div(id="wb-rot-note"),
        html.Div(dmc.Stack([
            dmc.Grid([
                dmc.GridCol(C.panel("This turn under each arm, by layer", "rot_arms", C.graph("wb-rot-arms", 360)),
                            span={"base": 12, "md": 7}),
                dmc.GridCol(C.panel("Angles before and after, at this layer", "rot_angles", html.Div([
                    dmc.SegmentedControl(id="wb-rot-arm", size="xs", value="equalise", fullWidth=True,
                                         data=[{"value": a, "label": a.replace("_", " ")} for a in theme.ARMS]),
                    C.graph("wb-rot-angles", 420),
                ])), span={"base": 12, "md": 5}),
            ], gutter="md"),
            dmc.Paper(html.Div(id="wb-rot-table"), withBorder=True, p="md", radius="md"),
            html.Div(id="wb-rot-extra-note"),
            dmc.Grid([
                dmc.GridCol(C.panel("Persistence after a single-layer rotation", "rot_persist",
                                    C.graph("wb-rot-persist", 300)), span={"base": 12, "md": 6}),
                dmc.GridCol(C.panel("Cumulative: re-imposed at every later layer", "rot_cum",
                                    C.graph("wb-rot-cum", 300)), span={"base": 12, "md": 6}),
            ], gutter="md", id="wb-rot-extra"),
        ], gap="md"), id="wb-rot-wrap"),
    ])

    tabs = dmc.Tabs(id="wb-tabs", value=tab, keepMounted=False, variant="outline", children=[
        dmc.TabsList([tab_("proximity", "Proximity"), tab_("geometry", "Geometry map"), tab_("lens", "Lens"),
                      tab_("patching", "Patching"), tab_("rotation", "Rotation")]),
        dmc.TabsPanel(prox, value="proximity", pt="md"),
        dmc.TabsPanel(geom, value="geometry", pt="md"),
        dmc.TabsPanel(lensp, value="lens", pt="md"),
        dmc.TabsPanel(patchp, value="patching", pt="md"),
        dmc.TabsPanel(rotp, value="rotation", pt="md"),
    ])

    return html.Div([
        dmc.Title("Board workbench", order=2, mb=4),
        dmc.Text("Pick a real board and see what every method shows for it, layer by layer.", c="dimmed", mb="md"),
        selector,
        board_section,
        html.Div(style={"height": "12px"}),
        layerbar,
        dcc.Interval(id="wb-interval", interval=650, disabled=True),
        tabs,
    ])


# ---------------------------------------------------------------- callbacks
def facts(model: str, b: Optional[dict]):
    if b is None:
        return C.empty_state("This board is not in the bundle for this model.")
    info = data.model_info(model)
    row = data.index_row(b["row_id"]) or {}
    has = (row.get("models", {}).get(model) or {}).get("has", {})
    ans = b.get("answer")
    if ans is None:
        verdict = dmc.Badge("no parseable answer", color="gray", variant="light")
    elif b.get("correct"):
        verdict = dmc.Badge("answer is a target", color="teal", variant="light")
    else:
        verdict = dmc.Badge("answer is not a target", color="red", variant="light")
    donor = b.get("donor")
    items = [
        dmc.Text(info["label"], size="xs", c="dimmed"),
        dmc.Group([dmc.Text("hint", size="sm", c="dimmed", w=110),
                   dmc.Text(b["hint"], fw=700, c=theme.WORD["hint"], size="lg")], gap=4),
        dmc.Group([dmc.Text("human target" + ("s" if len(b["targets"]) > 1 else ""), size="sm", c="dimmed", w=110),
                   dmc.Text(", ".join(b["targets"]), fw=600, c=theme.WORD["target"])], gap=4),
        dmc.Group([dmc.Text("model's answer", size="sm", c="dimmed", w=110),
                   dmc.Text(("◆ " + ans) if ans else "—", fw=600), verdict], gap=6),
    ]
    if donor:
        items.append(dmc.Group([dmc.Text("donor", size="sm", c="dimmed", w=110),
                                dmc.Text([html.Span(f"hint “{donor['hint']}” → "),
                                          html.B(donor["target"], style={"color": theme.WORD["donor"]})], size="sm")],
                               gap=4))
    pt = b.get("patching") or b.get("rotation")
    if pt:
        items.append(dmc.Group([C.stat("LD clean", f"{pt['ld_clean']:+.2f}", theme.WORD["target"]),
                                C.stat("LD corrupt", f"{pt['ld_corrupt']:+.2f}", theme.WORD["donor"])], gap="xs"))
    items.append(dmc.Text(f"{len(b['candidates'])} candidates · row #{b['row_id']}", size="xs", c="dimmed"))
    badges = []
    for k, lab in (("vectors", "2D vectors"), ("lens", "lens"), ("patching", "patching"), ("rotation", "rotation"),
                   ("attention", "attention")):
        badges.append(dmc.Badge(lab, color="teal" if has.get(k) else "gray", variant="light" if has.get(k) else "outline",
                                size="sm"))
    items.append(dmc.Group(badges, gap=4))
    return dmc.Stack(items, gap=8)


def _toggle(show: bool):
    return {"display": "block"} if show else {"display": "none"}


def register(app):
    @app.callback(Output("wb-board", "data"), Output("wb-count", "children"),
                  Input("wb-model", "value"), Input("wb-correct", "value"), Input("wb-has", "value"),
                  Input("wb-word", "value"), State("wb-board", "value"))
    def _options(model, correct, has, word, current):
        rows = filter_boards(model, correct or "all", has or [], word or "")
        opts = [{"value": str(b["row_id"]), "label": board_label(b)} for b in rows[:MAX_OPTIONS]]
        cur = _int(current)
        if _has_board(model, cur) and not any(o["value"] == str(cur) for o in opts):
            opts.insert(0, {"value": str(cur), "label": board_label(data.index_row(cur)) + "  (outside the filter)"})
        msg = f"{len(rows):,} boards match" + (f"; first {MAX_OPTIONS:,} listed" if len(rows) > MAX_OPTIONS else "")
        return opts, msg

    @app.callback(Output("wb-board", "value", allow_duplicate=True), Output("wb-random-note", "children"),
                  Input("wb-random", "n_clicks"), State("wb-model", "value"), State("wb-correct", "value"),
                  State("wb-has", "value"), State("wb-word", "value"), prevent_initial_call=True)
    def _random(n, model, correct, has, word):
        rows = filter_boards(model, correct or "all", has or [], word or "")
        if not rows:
            return no_update, "No board matches the filters."
        info = data.model_info(model)
        want = [k for k in ("lens", "patching", "rotation") if info["methods"].get(k)]
        rich = [b for b in rows if all(b["models"][model]["has"].get(k) for k in want)] or rows
        wrong = [b for b in rich if b["models"][model].get("correct") is False]
        rng = random.Random(n)
        pool = wrong if wrong and rng.random() < 0.5 else rich
        b = rng.choice(pool)
        mi = b["models"][model]
        why = (f"Picked a board where {info['short']} answered “{mi['answer']}” instead of "
               f"“{', '.join(b['targets'])}”." if mi.get("correct") is False else
               f"Picked a board with every measurement {info['short']} has.")
        return str(b["row_id"]), why

    @app.callback(Output("wb-board", "value", allow_duplicate=True),
                  Output("wb-random-note", "children", allow_duplicate=True),
                  Input("wb-model", "value"), State("wb-board", "value"), prevent_initial_call=True)
    def _model_board(model, current):
        # Keep the board when the new model has it; otherwise move to that model's default
        # board rather than leaving every panel empty. The random-pick note named the old model.
        cur = _int(current)
        keep = _has_board(model, cur)
        return (no_update if keep else str(default_board(model, {}))), ""

    @app.callback(Output("wb-layer", "max"), Output("wb-layer", "marks"), Output("wb-layer", "value", allow_duplicate=True),
                  Input("wb-model", "value"), State("wb-layer", "value"), prevent_initial_call=True)
    def _model_layers(model, layer):
        info = data.model_info(model)
        L = info["n_layers"]
        lay = _int(layer, info["peaks"][0])
        return L, slider_marks(info), max(0, min(L, lay))

    app.clientside_callback(
        """function(nI, nP, nN, value, max){
            const t = dash_clientside.callback_context.triggered.map(x => x.prop_id)[0] || '';
            let v = (value === undefined || value === null) ? 0 : value;
            if (t.startsWith('wb-interval')) { v = v >= max ? 0 : v + 1; }
            else if (t.startsWith('wb-prev')) { v = Math.max(0, v - 1); }
            else if (t.startsWith('wb-next')) { v = Math.min(max, v + 1); }
            else { return dash_clientside.no_update; }
            return v;
        }""",
        Output("wb-layer", "value", allow_duplicate=True),
        Input("wb-interval", "n_intervals"), Input("wb-prev", "n_clicks"), Input("wb-next", "n_clicks"),
        State("wb-layer", "value"), State("wb-layer", "max"), prevent_initial_call=True,
    )
    app.clientside_callback(
        """function(n, disabled){
            const playing = !disabled;
            return [playing, playing ? '▶ play' : '❚❚ pause'];
        }""",
        Output("wb-interval", "disabled"), Output("wb-play", "children"),
        Input("wb-play", "n_clicks"), State("wb-interval", "disabled"), prevent_initial_call=True,
    )
    app.clientside_callback(
        """function(model, board, layer, tab){
            if (!model) { return dash_clientside.no_update; }
            const q = new URLSearchParams();
            q.set('model', model);
            if (board) q.set('board', board);
            if (layer !== undefined && layer !== null) q.set('layer', layer);
            if (tab) q.set('tab', tab);
            const url = window.location.pathname + '?' + q.toString();
            if (window.location.pathname.startsWith('/workbench')) { window.history.replaceState(null, '', url); }
            return url;
        }""",
        Output("url-sync-dummy", "data"),
        Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-layer", "value"), Input("wb-tabs", "value"),
    )

    @app.callback(Output("wb-layer-num", "children"), Output("wb-layer-stage", "children"),
                  Input("wb-layer", "value"), Input("wb-model", "value"))
    def _readout(layer, model):
        info = data.model_info(model)
        lay = _layer(info, layer)
        return f"layer {lay} / {info['n_layers']}", stage_label(info, lay)

    @app.callback(Output("wb-tiles", "children"), Output("wb-tiles-caption", "children"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("wb-layer", "value"))
    def _tiles(model, row_id, _tab, layer):
        info, b = _ctx(model, row_id)
        if b is None:
            return C.empty_state("Choose a board."), ""
        lay = _layer(info, layer)
        return C.tiles(b, lay), f"shaded by cosine to “{b['hint']}” at layer {lay}"

    @app.callback(Output("wb-facts", "children"), Input("wb-model", "value"), Input("wb-board", "value"))
    def _facts(model, row_id):
        info, b = _ctx(model, row_id)
        return facts(model, b)

    # ---- proximity
    @app.callback(Output("wb-bar", "figure"), Output("wb-bar", "style"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("wb-layer", "value"),
                  Input("theme", "data"))
    def _bar(model, row_id, _tab, layer, mode):
        info, b = _ctx(model, row_id)
        if b is None:
            return theme.empty_figure("Choose a board.", mode), no_update
        h = F_prox.bar_height(b)
        return F_prox.cosine_bar(b, _layer(info, layer), mode), {"height": f"{h}px"}

    @app.callback(Output("wb-heat", "figure"), Output("wb-heat", "style"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("wb-layer", "value"),
                  Input("theme", "data"), Input("wb-heat-mode", "value"))
    def _heat(model, row_id, _tab, layer, mode, hm):
        info, b = _ctx(model, row_id)
        if b is None:
            return theme.empty_figure("Choose a board.", mode), no_update
        fig = F_prox.cosine_heatmap(b, _layer(info, layer), info["peaks"], mode, centred=(hm != "raw"))
        return fig, {"height": f"{fig.layout.height}px"}

    @app.callback(Output("wb-rank", "figure"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("wb-layer", "value"),
                  Input("theme", "data"))
    def _rank(model, row_id, _tab, layer, mode):
        info, b = _ctx(model, row_id)
        if b is None:
            return theme.empty_figure("Choose a board.", mode)
        return F_prox.target_rank(b, data.aggregates(model), _layer(info, layer), info["peaks"], mode)

    # ---- geometry
    @app.callback(Output("wb-angles", "figure"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("wb-layer", "value"),
                  Input("theme", "data"), Input("wb-angle-zoom", "value"))
    def _angles(model, row_id, _tab, layer, mode, zoom):
        info, b = _ctx(model, row_id)
        if b is None:
            return theme.empty_figure("Choose a board.", mode)
        return F_prox.angle_view(b, _layer(info, layer), mode, zoom=(zoom != "full"))

    @app.callback(Output("wb-proj", "figure"), Output("wb-proj-note", "children"), Output("wb-proj-wrap", "style"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("wb-layer", "value"),
                  Input("theme", "data"))
    def _proj(model, row_id, _tab, layer, mode):
        info, b = _ctx(model, row_id)
        if b is None or not b.get("projection"):
            return (theme.empty_figure("", mode), C.empty_state(
                "No stored vectors for this board, so there is no 2D map. The angle view on the left is exact "
                "for every board.", sample_note(model, "vectors") + " Filter by “2D vectors” to find one."),
                _toggle(False))
        # the figure itself states the method (exact radius, approximate direction)
        return F_prox.projection_map(b, _layer(info, layer), mode), None, _toggle(True)

    # ---- lens
    @app.callback(Output("wb-lens-note", "children"), Output("wb-lens-wrap", "style"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"))
    def _lens_avail(model, row_id, _tab):
        info, b = _ctx(model, row_id)
        if b is not None and b.get("lens"):
            return None, _toggle(True)
        return C.empty_state("No lens readout for this board.", sample_note(model, "lens")), _toggle(False)

    @app.callback(Output("wb-lens-rank", "figure"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("wb-layer", "value"),
                  Input("theme", "data"))
    def _lens_rank(model, row_id, _tab, layer, mode):
        info, b = _ctx(model, row_id)
        if b is None or not b.get("lens"):
            return theme.empty_figure("", mode)
        return F_lens.lens_rank(b, data.aggregates(model), _layer(info, layer), info["peaks"], mode)

    @app.callback(Output("wb-lens-slope", "figure"), Output("wb-lens-slope", "style"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("wb-layer", "value"),
                  Input("theme", "data"), Input("wb-lens-kind", "value"))
    def _lens_slope(model, row_id, _tab, layer, mode, kind):
        info, b = _ctx(model, row_id)
        if b is None or not b.get("lens"):
            return theme.empty_figure("", mode), no_update
        fig = F_lens.lens_vs_cosine(b, _layer(info, layer), kind or "raw", mode)
        return fig, {"height": f"{fig.layout.height}px"}

    # ---- patching
    @app.callback(Output("wb-patch-note", "children"), Output("wb-patch-wrap", "style"),
                  Output("wb-patch-prompt", "children"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"))
    def _patch_avail(model, row_id, _tab):
        info, b = _ctx(model, row_id)
        if b is None or not b.get("patching"):
            reason = (f"{info['short'] if info else 'This model'} was not patched."
                      if not info or not info["methods"].get("patching") else
                      "No patching data for this board. " + sample_note(model, "patching") +
                      "")
            tip = "Filter by “patching” to find a patched board." if info and info["methods"].get("patching") else None
            return C.empty_state(reason, tip), _toggle(False), None
        pr = b.get("prompt")
        if not pr:
            prompt = dmc.Text("The prompt tokens are not in the bundle for this board.", size="sm", c="dimmed")
        else:
            prompt = dmc.Stack([
                dmc.Text([html.B("clean"), f" (hint “{b['hint']}”)"], size="sm"),
                C.token_spans(pr["clean"]),
                dmc.Text([html.B("counterfactual"), f" (donor hint “{(b.get('donor') or {}).get('hint', '?')}”)"],
                         size="sm", mt="xs"),
                (C.token_spans(pr["corrupt"]) if pr.get("corrupt") else
                 dmc.Text(f"The same tokens with the hint “{b['hint']}” replaced by "
                          f"“{(b.get('donor') or {}).get('hint', '?')}” (and, where the model repeats the hint "
                          "in its answer, that repetition too). The donor was chosen so the two prompts have the "
                          "same length, so every position lines up.", size="sm", c="dimmed")),
                dmc.Group([C.legend_chip(theme.role_colour(r), theme.ROLE_LABEL[r]) for r in
                           ("hint", "cand_target", "cand_donor", "final", "p_read", "scaffold")] +
                          [C.legend_chip(theme.ROLE["cand_other"], "other roles (removing direction only)")],
                          gap="md", mt="xs"),
            ], gap=4)
        return None, _toggle(True), prompt

    @app.callback(Output("wb-patch-grid", "figure"), Output("wb-patch-grid", "style"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("wb-layer", "value"),
                  Input("theme", "data"), Input("wb-patch-dir", "value"))
    def _patch_grid(model, row_id, _tab, layer, mode, direction):
        info, b = _ctx(model, row_id)
        if b is None or not b.get("patching"):
            return theme.empty_figure("", mode), no_update
        fig = F_patch.board_grid(b, direction or "denoise", _layer(info, layer), mode)
        return fig, {"height": f"{fig.layout.height}px"}

    @app.callback(Output("wb-patch-ld", "figure"), Output("wb-patch-formula", "children"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("wb-layer", "value"),
                  Input("theme", "data"), Input("wb-patch-dir", "value"), Input("wb-patch-role", "value"))
    def _patch_ld(model, row_id, _tab, layer, mode, direction, role):
        info, b = _ctx(model, row_id)
        if b is None or not b.get("patching"):
            return theme.empty_figure("", mode), None
        pt = b["patching"]
        lay = _layer(info, layer)
        direction = direction or "denoise"
        vals = (pt.get(direction) or {}).get(role)
        e = None if vals is None else vals[lay]
        cl, co = pt.get("ld_clean"), pt.get("ld_corrupt")
        label = theme.ROLE_LABEL.get(role, role)
        if cl is None or co is None:
            fig = theme.empty_figure("This turn's clean and counterfactual logit differences are not in the "
                                     "bundle (it was patched but not rotated).", mode, height=220)
            if e is None or e != e:
                return fig, C.md(f"No value for *{label}* at layer {lay} on this turn.")
            return fig, C.md(f"$$e = {e:.3f}$$ for *{label}* at layer {lay}, in the "
                             f"{'restoring' if direction == 'denoise' else 'removing'} direction.")
        fig = F_patch.ld_number_line(cl, co, e, direction, role, mode)
        if e is None or e != e:
            body = f"No value for *{label}* at layer {lay} on this turn (the role has no tokens, or the ratio was not finite)."
        elif direction == "denoise":
            p = co + e * (cl - co)
            body = (f"$$e = \\frac{{\\mathrm{{LD}}_{{\\text{{patched}}}} - \\mathrm{{LD}}_{{\\text{{corrupt}}}}}}"
                    f"{{\\mathrm{{LD}}_{{\\text{{clean}}}} - \\mathrm{{LD}}_{{\\text{{corrupt}}}}}} = "
                    f"\\frac{{{p:.2f} - ({co:.2f})}}{{{cl:.2f} - ({co:.2f})}} = {e:.3f}$$"
                    f"Copying the clean state of *{label}* at layer {lay} into the "
                    f"counterfactual run brings back {_pct0(e)} of this turn's logit difference.")
        else:
            p = cl - e * (cl - co)
            body = (f"$$e_{{\\text{{nec}}}} = \\frac{{\\mathrm{{LD}}_{{\\text{{clean}}}} - \\mathrm{{LD}}_{{\\text{{patched}}}}}}"
                    f"{{\\mathrm{{LD}}_{{\\text{{clean}}}} - \\mathrm{{LD}}_{{\\text{{corrupt}}}}}} = "
                    f"\\frac{{{cl:.2f} - ({p:.2f})}}{{{cl:.2f} - ({co:.2f})}} = {e:.3f}$$"
                    f"Writing the counterfactual state of *{label}* at layer {lay} into "
                    f"the clean run takes away {_pct0(e)} of this turn's logit difference.")
        if pt.get("ld_source"):
            body += (f"\n\n*LD clean and LD corrupt are this turn's values from the {pt['ld_source']}; "
                     "LD patched is reconstructed from them and the stored e.*")
        if abs(cl - co) < 2:
            body += "\n\n*This turn's denominator is small, so its e is unstable.*"
        return fig, C.md(body)

    @app.callback(Output("wb-patch-curves", "figure"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("wb-layer", "value"),
                  Input("theme", "data"), Input("wb-patch-dir", "value"), Input("wb-patch-roles", "value"))
    def _patch_curves(model, row_id, _tab, layer, mode, direction, roles):
        info, b = _ctx(model, row_id)
        if b is None or not b.get("patching"):
            return theme.empty_figure("", mode)
        return F_patch.board_curves(b, data.aggregates(model), direction or "denoise", _layer(info, layer),
                                    info["peaks"], mode, roles=roles or ["p_read"])

    # ---- rotation
    @app.callback(Output("wb-rot-note", "children"), Output("wb-rot-wrap", "style"),
                  Output("wb-rot-extra-note", "children"), Output("wb-rot-extra", "style"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"))
    def _rot_avail(model, row_id, _tab):
        info, b = _ctx(model, row_id)
        if b is None or not b.get("rotation"):
            reason = (f"{info['short'] if info else 'This model'} was not rotated." if not info or not info["methods"].get("rotation") else
                      "No rotation data for this board. " + sample_note(model, "rotation"))
            tip = "Filter by “rotation” to find a rotated board." if info and info["methods"].get("rotation") else None
            return C.empty_state(reason, tip), _toggle(False), None, _toggle(False)
        rot = b["rotation"]
        has_extra = bool(rot.get("persistence") or rot.get("cumulative"))
        notes = []
        cum = rot.get("cumulative")
        if cum and not cum.get("valid_control", True):
            notes.append(dmc.Alert(text.PENDING["cum_invalid"], color="orange", variant="light", title="Pending"))
        if has_extra:
            notes.append(dmc.Text(text.PENDING["cum_text"], size="xs", c="dimmed"))
        else:
            notes.append(C.empty_state("No persistence or cumulative rows for this board.",
                                       "Those runs cover the rotation sample at a few start layers only."))
        return None, _toggle(True), notes, _toggle(has_extra)

    @app.callback(Output("wb-rot-arms", "figure"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("wb-layer", "value"),
                  Input("theme", "data"))
    def _rot_arms(model, row_id, _tab, layer, mode):
        info, b = _ctx(model, row_id)
        if b is None or not b.get("rotation"):
            return theme.empty_figure("", mode)
        return F_rot.board_arms(b, _layer(info, layer), info["peaks"], mode)

    @app.callback(Output("wb-rot-angles", "figure"), Output("wb-rot-table", "children"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("wb-layer", "value"),
                  Input("theme", "data"), Input("wb-rot-arm", "value"))
    def _rot_angles(model, row_id, _tab, layer, mode, arm):
        info, b = _ctx(model, row_id)
        if b is None or not b.get("rotation"):
            return theme.empty_figure("", mode), None
        lay = _layer(info, layer)
        rows = F_rot.cos_table(b, lay)
        head = dmc.TableThead(dmc.TableTr([dmc.TableTh(h) for h in
                                           ("arm", "cos target (before → after)", "cos donor's target (before → after)",
                                            "LD intervened", "share of LD removed")]))
        body = dmc.TableTbody([dmc.TableTr([
            dmc.TableTd([C.legend_chip(theme.ARM[r["key"]], r["arm"])]), dmc.TableTd(r["target"]),
            dmc.TableTd(r["donor"]), dmc.TableTd(r["ld"]), dmc.TableTd(r["removed"])],
            style={"fontWeight": 600} if r["key"] == arm else None) for r in rows])
        rot = b["rotation"]
        table = dmc.Stack([
            dmc.Text(f"Layer {lay}: LD clean {rot['ld_clean']:+.2f}, LD corrupt {rot['ld_corrupt']:+.2f}, pool mean "
                     f"cosine {rot['cos_pool_mean'][lay]:.4f}. Each arm acts at this layer only (α = 1).", size="sm"),
            dmc.Table([head, body], striped=True, highlightOnHover=True, className="cn-table"),
        ], gap="xs")
        return F_rot.angle_diagram(b, lay, arm or "equalise", mode), table

    @app.callback(Output("wb-rot-persist", "figure"), Output("wb-rot-cum", "figure"),
                  Input("wb-model", "value"), Input("wb-board", "value"), Input("wb-tabs", "value"), Input("theme", "data"))
    def _rot_extra(model, row_id, _tab, mode):
        info, b = _ctx(model, row_id)
        if b is None or not b.get("rotation"):
            return theme.empty_figure("", mode), theme.empty_figure("", mode)
        return F_rot.board_persistence(b, mode), F_rot.board_cumulative(b, mode)
