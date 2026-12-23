"""Overview: the question, the pipeline, a glossary, and how to use the workbench."""

from __future__ import annotations

import dash_mantine_components as dmc
from dash import Input, Output, dcc, html

from .. import components as C
from .. import data, text, theme
from ..figures import toys


def _sample_line(man: dict) -> str:
    s = man.get("samples", {})
    short = {m["key"]: m["short"] for m in man["models"]}
    def part(kind):
        d = s.get(kind) or {}
        return ", ".join(f"{n:,} in {short.get(k, k)}" for k, n in d.items() if n)
    out = f"{man['n_turns']:,} turns."
    if part("patching") or part("rotation"):
        out += (" Patching and rotation use a random draw of 1,500 turns, about 81% with a single target (patched: "
                f"{part('patching') or 'none'}; rotated: {part('rotation') or 'none'}).")
    return out


def layout(params: dict):
    man = data.manifest()
    models = man["models"]
    model_rows = [
        dmc.TableTr([
            dmc.TableTd(m["label"]), dmc.TableTd(str(m["n_layers"])),
            dmc.TableTd(f"{m['peaks'][0]} and {m['peaks'][1]}"),
            dmc.TableTd(", ".join(k for k in ("geometry", "lens", "patching", "rotation") if m["methods"].get(k))),
        ]) for m in models
    ]
    glossary = dmc.SimpleGrid(cols={"base": 1, "md": 2}, spacing="lg", verticalSpacing="sm", children=[
        html.Div([dmc.Text(term, fw=650, size="sm"), dmc.Text(defn, size="sm", c="dimmed")]) for term, defn in text.GLOSSARY
    ])
    return dmc.Stack([
        dmc.Stack([
            dmc.Title("Is vector similarity a proxy for a language model's decisions?", order=1),
            C.md(text.QUESTION),
            dmc.Group([
                dmc.Anchor(dmc.Button("Open the board workbench", variant="filled"), href="/workbench", refresh=False),
                dmc.Anchor(dmc.Button("Read the methods", variant="light"), href="/methods/proximity", refresh=False),
                dmc.Anchor(dmc.Button("Aggregate results", variant="subtle"), href="/results", refresh=False),
            ]),
        ], className="cn-hero", gap="sm"),
        dmc.Paper([
            dmc.Title("The pipeline", order=3, mb="xs"),
            C.graph("overview-pipeline", 430),
            C.md(text.PIPELINE),
        ], withBorder=True, p="md", radius="md"),
        dmc.SimpleGrid(cols={"base": 1, "md": 2}, spacing="md", children=[
            dmc.Paper([
                dmc.Title("How to use the workbench", order=3, mb="xs"),
                C.md(text.HOW_TO_USE),
                dmc.Title("One colour code everywhere", order=5, mt="md", mb=4),
                C.word_legend(),
                dmc.Group([C.legend_chip(theme.role_colour(r), theme.ROLE_LABEL[r]) for r in theme.MAIN_ROLES],
                          gap="md", mt="xs"),
                dmc.Group([C.legend_chip(theme.ARM[a], theme.ARM_LABEL[a]) for a in theme.ARMS], gap="md", mt="xs"),
            ], withBorder=True, p="md", radius="md"),
            dmc.Paper([
                dmc.Title("Models", order=3, mb="xs"),
                dmc.Table([
                    dmc.TableThead(dmc.TableTr([dmc.TableTh("model"), dmc.TableTh("layers"),
                                                dmc.TableTh("similarity peaks"), dmc.TableTh("measured")])),
                    dmc.TableTbody(model_rows),
                ], striped=True, highlightOnHover=True),
                dmc.Text(_sample_line(man), size="sm", c="dimmed", mt="sm"),
            ], withBorder=True, p="md", radius="md"),
        ]),
        dmc.Paper([dmc.Title("Glossary", order=3, mb="xs"), glossary], withBorder=True, p="md", radius="md"),
    ], gap="lg")


def register(app):
    @app.callback(Output("overview-pipeline", "figure"), Input("theme", "data"))
    def _pipeline(mode):
        return toys.pipeline_diagram(mode or "light")
