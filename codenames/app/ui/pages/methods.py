"""One didactic page per method: definition, design choices, scope, result, toy."""

from __future__ import annotations

import dash_mantine_components as dmc
from dash import Input, Output, html

from .. import components as C
from .. import data, text, theme
from ..figures import lens as F_lens
from ..figures import patching as F_patch
from ..figures import proximity as F_prox
from ..figures import rotation as F_rot
from ..figures import toys

METHOD_KEYS = ["proximity", "lens", "patching", "rotation"]


def _models_with(method: str):
    return [m for m in data.manifest()["models"] if m["methods"].get(method)]


def _model_select(id_, method: str):
    ms = _models_with(method)
    return dmc.SegmentedControl(id=id_, size="xs", value=ms[0]["key"] if ms else None,
                                data=[{"value": m["key"], "label": m["short"]} for m in ms])


def _section(title, children):
    return dmc.Paper([dmc.Title(title, order=3, mb="xs")] + list(children), withBorder=True, p="md", radius="md")


_PENDING_WORDS = {"patching": ("patched",), "rotation": ("rotat", "overwrite", "cumulative")}


def _pending(key):
    """The manifest's pending notes that concern this method."""
    words = _PENDING_WORDS.get(key, ())
    notes = [p for m in data.manifest()["models"] for p in m.get("pending", [])
             if any(w in p.lower() for w in words)]
    return [dmc.Alert(n, color="orange", variant="light", title="Pending", mb="xs") for n in dict.fromkeys(notes)]


def _slider(id_, label, lo, hi, value, step=1, marks=None):
    return html.Div([
        dmc.Text(label, size="sm", fw=500),
        dmc.Slider(id=id_, min=lo, max=hi, value=value, step=step, updatemode="drag", marks=marks or [],
                   mb="lg" if marks else "sm"),
    ])


def _aggregate(key):
    if key == "proximity":
        return [
            dmc.Group([
                dmc.Switch(id="m-geo-norm", label="normalise depth", checked=True, size="sm"),
                dmc.Switch(id="m-geo-margin", label="standardised margin instead of top-1", checked=False, size="sm"),
            ], gap="lg", mb="xs"),
            C.graph("m-geo-agg", 400),
        ]
    if key == "lens":
        return [dmc.Switch(id="m-lens-norm", label="normalise depth", checked=False, size="sm", mb="xs"),
                C.graph("m-lens-agg", 400)]
    if key == "patching":
        return [
            dmc.Group([_model_select("m-patch-model", "patching"),
                       dmc.SegmentedControl(id="m-patch-dir", size="xs", value="denoise",
                                            data=[{"value": "denoise", "label": "restore"},
                                                  {"value": "noise", "label": "remove"}])], gap="md", mb="xs"),
            C.graph("m-patch-agg", 420),
            dmc.Text("Grey bands: the two similarity peaks. Dashed grey: random positions with the same token count. "
                     "Dotted: the sign-flip permutation family-wise threshold.", size="xs", c="dimmed"),
        ]
    if key == "rotation":
        return [
            dmc.Group([_model_select("m-rot-model", "rotation")], mb="xs"),
            C.graph("m-rot-sweep", 400),
            dmc.Text("Single-layer sweep at α = 1. Crosses (click “overwrite” in the legend to show them; in Qwen they reach almost 60%): overwriting every candidate span with its counterfactual "
                     "state (reverse patch) on the rotation's formula, the reference for how much the candidate states "
                     "matter at that layer at all.", size="xs", c="dimmed", mb="sm"),
            dmc.SimpleGrid(cols={"base": 1, "md": 2}, children=[
                html.Div([dmc.Title("Dose response at the two peaks", order=5), C.graph("m-rot-dose", 360)]),
                html.Div([dmc.Title("Single-layer vs cumulative", order=5), C.graph("m-rot-cum", 360),
                          html.Div(id="m-rot-cum-note")]),
            ]),
            dmc.Title("Persistence after a single-layer rotation", order=5, mt="sm"),
            C.graph("m-rot-persist", 340),
            dmc.Text(text.PENDING["cum_text"], size="xs", c="dimmed"),
        ]
    return []


def _toy(key):
    if key == "proximity":
        return [
            dmc.SimpleGrid(cols={"base": 1, "md": 3}, children=[
                _slider("toy-prox-a0", "angle of bond (target)", 0, 180, 30),
                _slider("toy-prox-a1", "angle of spring", 0, 180, 70),
                _slider("toy-prox-a2", "angle of ghost", 0, 180, 110),
                _slider("toy-prox-a3", "angle of point (a rival)", 0, 180, 45),
                _slider("toy-prox-aniso", "shared direction (anisotropy)", 0, 4, 0, step=0.1),
            ]),
            C.graph("toy-prox", 380),
            html.Div(id="toy-prox-stats"),
        ]
    if key == "lens":
        return [
            dmc.SimpleGrid(cols={"base": 1, "md": 2}, children=[
                _slider("toy-lens-t", "depth (toy)", 0, 1, 0.3, step=0.02),
                _slider("toy-lens-drift", "basis drift in early layers (degrees)", 0, 90, 50),
            ]),
            C.graph("toy-lens", 330),
            html.Div(id="toy-lens-note"),
        ]
    if key == "patching":
        return [
            dmc.SimpleGrid(cols={"base": 1, "md": 3}, children=[
                _slider("toy-patch-handover", "hand-over layer (toy)", 2, 10, 6),
                _slider("toy-patch-layer", "patch at layer", 0, 12, 3),
                html.Div([dmc.Text("patch the role", size="sm", fw=500),
                          dmc.SegmentedControl(id="toy-patch-role", size="xs", value="hint", fullWidth=True,
                                               data=[{"value": r, "label": theme.ROLE_LABEL[r].replace("'s candidate span", "")}
                                                     for r in toys.PATCH_TOY_POS])]),
            ]),
            C.graph("toy-patch", 300),
            html.Div(id="toy-patch-numbers"),
        ]
    if key == "rotation":
        return [
            dmc.SimpleGrid(cols={"base": 1, "md": 3}, children=[
                _slider("toy-rot-alpha", "α (dose)", 0, 1, 1, step=0.05,
                        marks=[{"value": v, "label": str(v)} for v in (0, 0.25, 0.5, 0.75, 1)]),
                _slider("toy-rot-t0", "bond's angle to the hint (target)", 5, 85, 38),
                _slider("toy-rot-t3", "point's angle to the hint (donor)", 5, 85, 71),
                _slider("toy-rot-t1", "spring's angle", 5, 85, 52),
                _slider("toy-rot-t2", "ghost's angle", 5, 85, 63),
                html.Div([dmc.Text("show", size="sm", fw=500),
                          dmc.ChipGroup(id="toy-rot-show", multiple=True, value=["equalise", "displacement"], children=[
                              dmc.Chip("equalise", value="equalise", color="teal", size="xs"),
                              dmc.Chip("control", value="displacement", color="gray", size="xs")])]),
            ]),
            C.graph("toy-rot", 520),
            html.Div(id="toy-rot-table"),
        ]
    return []


def layout(key: str, params: dict):
    M = text.METHODS[key]
    return dmc.Stack([
        dmc.Group([dmc.Anchor(text.METHODS[k]["title"].split(":")[0], href=f"/methods/{k}", refresh=False, size="sm",
                              fw=700 if k == key else 400, c="teal" if k == key else "dimmed") for k in METHOD_KEYS], gap="lg"),
        dmc.Title(M["title"], order=1),
        dmc.Text(M["lede"], size="lg", c="dimmed", className="cn-hero"),
        _section("Definition", [C.md(M["definition"])]),
        _section("Why it was implemented this way", [C.md(M["why"])]),
        dmc.SimpleGrid(cols={"base": 1, "md": 2}, children=[
            _section("What it can show", [C.md(M["can"])]),
            _section("What it cannot show", [C.md(M["cannot"])]),
        ]),
        _section("Aggregate result", [C.md(M["result"])] + _pending(key) + _aggregate(key)),
        _section("Try it: a toy illustration", [C.md(M["toy"])] + _toy(key)),
        dmc.Group([
            dmc.Anchor(dmc.Button("See it on a real board", variant="light"),
                       href=f"/workbench?tab={'geometry' if key == 'proximity' else key}", refresh=False),
        ]),
    ], gap="md")


def register(app):
    labels = lambda: {m["key"]: m["short"] for m in data.manifest()["models"]}  # noqa: E731

    @app.callback(Output("m-geo-agg", "figure"), Input("m-geo-norm", "checked"), Input("m-geo-margin", "checked"),
                  Input("theme", "data"))
    def _geo(norm, margin, mode):
        aggs = {m: data.aggregates(m) for m in data.model_keys()}
        peaks = {m["key"]: m["peaks"] for m in data.manifest()["models"]}
        return F_prox.geometry_curves(aggs, labels(), mode, normalise=bool(norm), peaks=peaks, show_margin=bool(margin))

    @app.callback(Output("m-lens-agg", "figure"), Input("m-lens-norm", "checked"), Input("theme", "data"))
    def _lens(norm, mode):
        aggs = {m: data.aggregates(m) for m in data.model_keys()}
        return F_lens.lens_curves(aggs, labels(), mode, normalise=bool(norm))

    @app.callback(Output("m-patch-agg", "figure"), Input("m-patch-model", "value"), Input("m-patch-dir", "value"),
                  Input("theme", "data"))
    def _patch(model, direction, mode):
        if not model:
            return theme.empty_figure("No patched model in the bundle.", mode)
        info = data.model_info(model)
        agg = data.aggregates(model)
        em = ((agg.get("lens") or {}).get("emergence") or {}).get("raw")
        roles = list(theme.MAIN_ROLES) + (["cand_all", "list_scaffold", "question"] if direction == "noise" else [])
        return F_patch.aggregate_curves(agg, direction or "denoise", info["peaks"], mode, roles=roles, emergence=em)

    @app.callback(Output("m-rot-sweep", "figure"), Output("m-rot-dose", "figure"), Output("m-rot-cum", "figure"),
                  Output("m-rot-persist", "figure"), Output("m-rot-cum-note", "children"),
                  Input("m-rot-model", "value"), Input("theme", "data"))
    def _rot(model, mode):
        if not model:
            e = theme.empty_figure("No rotated model in the bundle.", mode)
            return e, e, e, e, None
        info = data.model_info(model)
        agg = data.aggregates(model)
        cum = (agg.get("rotation") or {}).get("cumulative") or {}
        note = (dmc.Text(text.PENDING["cum_invalid"], size="xs", c="orange")
                if cum and not cum.get("valid_control", True) else None)
        return (F_rot.sweep_curves(agg, info["peaks"], mode), F_rot.dose_curves({model: agg}, labels(), mode),
                F_rot.cumulative_bars(agg, mode), F_rot.persistence_curves(agg, mode), note)

    # ---- toys
    @app.callback(Output("toy-prox", "figure"), Output("toy-prox-stats", "children"),
                  Input("toy-prox-a0", "value"), Input("toy-prox-a1", "value"), Input("toy-prox-a2", "value"),
                  Input("toy-prox-a3", "value"), Input("toy-prox-aniso", "value"), Input("theme", "data"))
    def _toy_prox(a0, a1, a2, a3, aniso, mode):
        angles = [a0 or 0, a1 or 0, a2 or 0, a3 or 0]
        s = toys.proximity_toy_stats(angles, aniso or 0)
        stats = dmc.Group([
            C.stat("nearest to the hint", s["top1"], theme.WORD["target"] if s["top1"] == "bond" else None),
            C.stat("raw margin", f"{s['raw_margin']:+.3f}"),
            C.stat("mean pairwise cosine", f"{s['mean_pair']:.3f}"),
            C.stat("standardised margin", f"{s['std_margin']:+.2f}"),
        ], gap="sm")
        return toys.proximity_toy(angles, aniso or 0, mode), stats

    @app.callback(Output("toy-lens", "figure"), Output("toy-lens-note", "children"),
                  Input("toy-lens-t", "value"), Input("toy-lens-drift", "value"), Input("theme", "data"))
    def _toy_lens(t, drift, mode):
        t = 0.0 if t is None else t
        lg = toys.lens_toy_logits(t, drift or 0)
        words = [w for w, _, _ in toys.LENS_VOCAB]
        cand = [i for i, (_, _, c) in enumerate(toys.LENS_VOCAB) if c]
        top_raw = words[max(range(len(words)), key=lambda i: lg["raw"][i])]
        top_raw_c = words[max(cand, key=lambda i: lg["raw"][i])]
        top_tuned_c = words[max(cand, key=lambda i: lg["tuned"][i])]
        note = dmc.Group([
            C.stat("raw, full vocabulary", top_raw),
            C.stat("raw, candidates only", top_raw_c, theme.WORD["target"] if top_raw_c == "bond" else None),
            C.stat("tuned, candidates only", top_tuned_c, theme.WORD["target"] if top_tuned_c == "bond" else None),
        ], gap="sm")
        return toys.lens_toy(t, drift or 0, mode), note

    @app.callback(Output("toy-patch", "figure"), Output("toy-patch-numbers", "children"),
                  Input("toy-patch-handover", "value"), Input("toy-patch-layer", "value"), Input("toy-patch-role", "value"),
                  Input("theme", "data"))
    def _toy_patch(handover, layer, role, mode):
        handover, layer, role = handover or 6, layer or 0, role or "hint"
        n = toys.patching_toy_numbers(handover, role, layer)
        out = dmc.Stack([
            dmc.Group([C.stat("LD clean", f"{n['ld_clean']:+.1f}", theme.WORD["target"]),
                       C.stat("LD corrupt", f"{n['ld_corrupt']:+.1f}", theme.WORD["donor"]),
                       C.stat("LD patched", f"{n['ld_patched']:+.1f}", theme.role_colour(role, mode)),
                       C.stat("e", f"{n['e']:.2f}")], gap="sm"),
            C.md(f"$$e = \\frac{{{n['ld_patched']:.1f} - ({n['ld_corrupt']:.1f})}}{{{n['ld_clean']:.1f} - ({n['ld_corrupt']:.1f})}}"
                 f" = {n['e']:.2f}$$ In this toy the hint's information sits at the hint position until layer "
                 f"{handover} and at p_read after it, so patching the hint restores the answer only early and patching "
                 "p_read only late; a single candidate span restores little at any layer."),
        ], gap="xs")
        return toys.patching_toy(handover, role, layer, mode=mode), out

    @app.callback(Output("toy-rot", "figure"), Output("toy-rot-table", "children"),
                  Input("toy-rot-alpha", "value"), Input("toy-rot-t0", "value"), Input("toy-rot-t1", "value"),
                  Input("toy-rot-t2", "value"), Input("toy-rot-t3", "value"), Input("toy-rot-show", "value"),
                  Input("theme", "data"))
    def _toy_rot(alpha, t0, t1, t2, t3, show, mode):
        theta = [t0 or 38, t1 or 52, t2 or 63, t3 or 71]
        alpha = 0.0 if alpha is None else alpha
        st = toys.rotation_toy_state(theta, toys.ROT_DEFAULT["phi"], toys.ROT_DEFAULT["norm"], alpha)
        head = dmc.TableThead(dmc.TableTr([dmc.TableTh(h) for h in (
            "word", "cos before", "cos after equalise", "distance moved", "cos after control", "distance moved (control)")]))
        body = dmc.TableTbody([dmc.TableTr([
            dmc.TableTd(C.legend_chip(theme.WORD[s["kind"]], s["word"])), dmc.TableTd(f"{s['cos']:.3f}"),
            dmc.TableTd(f"{s['cos_eq']:.3f}"), dmc.TableTd(f"{s['d_eq']:.3f}"), dmc.TableTd(f"{s['cos_disp']:.3f}"),
            dmc.TableTd(f"{s['d_disp']:.3f}")]) for s in st])
        table = dmc.Stack([
            dmc.Table([head, body], striped=True, className="cn-table"),
            dmc.Text("Equalise changes every cosine toward the pool mean; the control moves each word exactly as far "
                     "and changes none. Norms are unchanged in both. The paper's control uses a random direction "
                     "orthogonal to the hint and the candidate in the full space; in 3D that direction is the circle "
                     "around the hint axis.", size="xs", c="dimmed"),
        ], gap="xs")
        return toys.rotation_toy(theta, toys.ROT_DEFAULT["phi"], toys.ROT_DEFAULT["norm"], alpha, show or [], mode), table
