"""Dash app factory: the shell (header, navigation, theme), the router, and page registration."""

from __future__ import annotations

import os
from urllib.parse import parse_qs

import dash
import dash_mantine_components as dmc
from dash import Input, Output, State, dcc, html

from . import data, text
from .pages import methods, overview, results, workbench

HOST = "127.0.0.1"
PORT = 8777

NAV = [
    ("/", "Overview"),
    ("/workbench", "Board workbench"),
    ("/methods/proximity", "Proximity"),
    ("/methods/lens", "Lens"),
    ("/methods/patching", "Patching"),
    ("/methods/rotation", "Rotation"),
    ("/results", "Results"),
]

MANTINE_THEME = {
    "primaryColor": "teal",
    "fontFamily": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
    "headings": {"fontFamily": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
                 "fontWeight": "650"},
    "defaultRadius": "md",
}


def parse_search(search: str | None) -> dict:
    if not search:
        return {}
    q = parse_qs(search.lstrip("?"))
    return {k: v[0] for k, v in q.items() if v}


def render_page(pathname: str | None, search: str | None = None):
    """Return the layout for a path. Pure apart from data access (tests call it)."""
    params = parse_search(search)
    path = (pathname or "/").rstrip("/") or "/"
    if path == "/":
        return overview.layout(params)
    if path == "/workbench":
        return workbench.layout(params)
    if path.startswith("/methods/"):
        key = path.split("/", 2)[2]
        if key in methods.METHOD_KEYS:
            return methods.layout(key, params)
    if path == "/results":
        return results.layout(params)
    return dmc.Container([
        dmc.Title("Page not found", order=2, mt="xl"),
        dmc.Text(f"There is no page at {path}.", c="dimmed"),
        dmc.Anchor("Back to the overview", href="/", refresh=False),
    ])


def _header():
    links = [dmc.Anchor(label, href=href, refresh=False, underline="never", size="sm", fw=500,
                        id={"type": "nav", "href": href}, className="cn-navlink")
             for href, label in NAV]
    return dmc.AppShellHeader(
        dmc.Group([
            dmc.Group([
                dmc.Text("Codenames", fw=700, size="lg"),
                dmc.Text("· similarity, lens, patching, rotation", c="dimmed", size="sm", visibleFrom="lg"),
            ], gap=6),
            dmc.Group(links, gap="lg", className="cn-nav", visibleFrom="sm"),
            dmc.Box(dmc.Menu([
                dmc.MenuTarget(dmc.ActionIcon("☰", variant="default", size="lg", **{"aria-label": "pages"})),
                dmc.MenuDropdown([dmc.MenuItem(label, href=href) for href, label in NAV]),
            ]), hiddenFrom="sm"),
            dmc.Group([
                dmc.Badge("mock data", color="orange", variant="light", id="mock-badge",
                          style={"display": "inline-flex" if data.is_mock() else "none"}),
                dmc.Switch(id="theme-switch", label="dark", size="sm", onLabel="", offLabel=""),
            ], gap="sm"),
        ], justify="space-between", h="100%", px="lg", wrap="nowrap"),
    )


def build_layout():
    return dmc.MantineProvider(
        id="mantine-provider", theme=MANTINE_THEME, defaultColorScheme="light", forceColorScheme="light",
        children=[
            dcc.Location(id="url", refresh="callback-nav"),
            dcc.Store(id="theme", storage_type="local", data="light"),
            dcc.Store(id="url-sync-dummy"),
            dmc.AppShell([
                _header(),
                dmc.AppShellMain(
                    dmc.Container([
                        dmc.Alert(text.MOCK_BANNER, color="orange", variant="light", mb="md",
                                  title="Synthetic data") if data.is_mock() else None,
                        html.Div(id="page"),
                    ], size="xl", px="md", pb="xl"),
                ),
            ], header={"height": 60}, padding="md"),
        ],
    )


def create_app() -> dash.Dash:
    here = os.path.dirname(os.path.abspath(__file__))
    app = dash.Dash(
        __name__, title="Codenames interpretability workbench", suppress_callback_exceptions=True,
        assets_folder=os.path.join(here, "assets"), update_title=None,
    )
    app.layout = build_layout

    @app.callback(Output("page", "children"), Input("url", "pathname"), State("url", "search"))
    def _route(pathname, search):
        return render_page(pathname, search)

    @app.callback(Output("theme", "data"), Input("theme-switch", "checked"), prevent_initial_call=True)
    def _theme(checked):
        return "dark" if checked else "light"

    app.clientside_callback(
        "function(t){ return t === 'dark' ? 'dark' : 'light'; }",
        Output("mantine-provider", "forceColorScheme"), Input("theme", "data"),
    )
    # On first load, show the stored theme on the switch.
    app.clientside_callback(
        "function(_, t){ return t === 'dark'; }",
        Output("theme-switch", "checked"), Input("url", "pathname"), State("theme", "data"),
    )
    # Highlight the current page in the header.
    app.clientside_callback(
        """function(path){
            const ctx = dash_clientside.callback_context;
            const ids = ctx.outputs_list.map(o => o.id.href);
            const p = (path || '/').replace(/\\/$/, '') || '/';
            return ids.map(h => (h === p || (h !== '/' && p.startsWith(h))) ? 'teal' : 'dimmed');
        }""",
        Output({"type": "nav", "href": dash.ALL}, "c"), Input("url", "pathname"),
    )
    workbench.register(app)
    methods.register(app)
    results.register(app)
    overview.register(app)
    return app


def main() -> None:
    app = create_app()
    src = "mock data (no app/data bundle found)" if data.is_mock() else "app/data bundle"
    print(f"Codenames workbench on http://{HOST}:{PORT}/  ({src})", flush=True)
    app.run(host=HOST, port=PORT, debug=False)
