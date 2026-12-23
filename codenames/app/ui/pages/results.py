"""Results: the aggregate charts of every model, side by side."""

from __future__ import annotations

import dash_mantine_components as dmc
from dash import Input, Output, html

from .. import components as C
from .. import data, text, theme
from ..figures import lens as F_lens
from ..figures import patching as F_patch
from ..figures import proximity as F_prox
from ..figures import rotation as F_rot


def _card(title, note, children):
    return dmc.Paper([dmc.Title(title, order=3), dmc.Text(note, size="sm", c="dimmed", mb="xs")] + list(children),
                     withBorder=True, p="md", radius="md")


def layout(params: dict):
    man = data.manifest()
    patched = [m for m in man["models"] if m["methods"].get("patching")]
    rotated = [m for m in man["models"] if m["methods"].get("rotation")]
    pend = [m for m in man["models"] if m.get("pending")]
    return dmc.Stack([
        dmc.Title("Aggregate results", order=1),
        dmc.Text("Every curve is computed over turns; bands are 95% bootstrap intervals over turns.", c="dimmed"),
        dmc.Group([dmc.Switch(id="r-norm", label="normalise depth (layer / last layer)", checked=True, size="sm")]),
        _card("Similarity peaks twice", text.RESULTS_NOTES["geometry"], [C.graph("r-geo", 400)]),
        _card("The lens at the output position", text.RESULTS_NOTES["lens"], [C.graph("r-lens", 400)]),
        _card("Patching, restoring direction", text.RESULTS_NOTES["patching"], [
            dmc.SimpleGrid(cols=1, children=[
                html.Div([dmc.Text(m["label"], fw=600, size="sm"), C.graph(f"r-patch-{m['key']}", 380)]) for m in patched
            ]),
        ]),
        _card("Equalising the cosines at one layer", text.RESULTS_NOTES["rotation"], [
            dmc.SimpleGrid(cols={"base": 1, "md": max(1, len(rotated))}, children=[
                html.Div([dmc.Text(m["label"], fw=600, size="sm"), C.graph(f"r-rot-{m['key']}", 380)]) for m in rotated
            ]),
            dmc.Title("Dose response", order=5, mt="sm"),
            C.graph("r-dose", 360),
        ]),
        _card("Holding the cosines equal over depth", text.RESULTS_NOTES["cumulative"], [
            dmc.SimpleGrid(cols={"base": 1, "md": max(1, len(rotated))}, children=[
                html.Div([dmc.Text(m["label"], fw=600, size="sm"), C.graph(f"r-cum-{m['key']}", 360)]) for m in rotated
            ]),
        ]),
        dmc.Paper([dmc.Title("Pending and not run", order=4, mb="xs")] +
                  [dmc.Text([html.B(m["short"] + ": "), p], size="sm", className="cn-pending", mb=6)
                   for m in pend for p in m["pending"]], withBorder=True, p="md", radius="md"),
    ], gap="md")


def register(app):
    def labels():
        return {m["key"]: m["short"] for m in data.manifest()["models"]}

    @app.callback(Output("r-geo", "figure"), Output("r-lens", "figure"), Input("r-norm", "checked"), Input("theme", "data"))
    def _curves(norm, mode):
        aggs = {m: data.aggregates(m) for m in data.model_keys()}
        peaks = {m["key"]: m["peaks"] for m in data.manifest()["models"]}
        return (F_prox.geometry_curves(aggs, labels(), mode, normalise=bool(norm), peaks=peaks),
                F_lens.lens_curves(aggs, labels(), mode, normalise=bool(norm)))

    man = None
    try:
        man = data.manifest()
    except Exception:  # pragma: no cover - data missing at import
        man = {"models": []}
    for m in man["models"]:
        if m["methods"].get("patching"):
            key = m["key"]

            @app.callback(Output(f"r-patch-{key}", "figure"), Input("theme", "data"))
            def _p(mode, key=key):
                info = data.model_info(key)
                agg = data.aggregates(key)
                em = ((agg.get("lens") or {}).get("emergence") or {}).get("raw")
                return F_patch.aggregate_curves(agg, "denoise", info["peaks"], mode, emergence=em, height=380)
        if m["methods"].get("rotation"):
            key = m["key"]

            @app.callback(Output(f"r-rot-{key}", "figure"), Input("theme", "data"))
            def _r(mode, key=key):
                info = data.model_info(key)
                return F_rot.sweep_curves(data.aggregates(key), info["peaks"], mode,
                                          arms=["equalise", "displacement"], height=380)

            @app.callback(Output(f"r-cum-{key}", "figure"), Input("theme", "data"))
            def _c(mode, key=key):
                return F_rot.cumulative_bars(data.aggregates(key), mode)

    @app.callback(Output("r-dose", "figure"), Input("theme", "data"))
    def _dose(mode):
        aggs = {m: data.aggregates(m) for m in data.model_keys() if data.model_info(m)["methods"].get("rotation")}
        return F_rot.dose_curves(aggs, labels(), mode)
