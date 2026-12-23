"""Every page renders, every callback's ids exist in some page, and the server
answers the routes Dash needs."""

import json

import pytest
from dash.development.base_component import Component

from codenames.app.ui import app as A
from codenames.app.ui import data
from codenames.app.ui.pages import methods, workbench

PATHS = ["/", "/workbench", "/workbench?model=qwen&board=0&layer=9&tab=rotation",
         "/workbench?model=llama&tab=patching", "/results", "/nope"] + \
        [f"/methods/{k}" for k in methods.METHOD_KEYS]


def _outputs(key):
    """Output specs of a callback_map key: 'id.prop' or '..a.p...b.q..'."""
    parts = key[2:-2].split("...") if key.startswith("..") else [key]
    return [p.split("@")[0] for p in parts]


def _ids(component, out):
    if isinstance(component, Component):
        cid = getattr(component, "id", None)
        if cid is not None:
            out.add(json.dumps(cid, sort_keys=True) if isinstance(cid, dict) else cid)
        for prop in component._prop_names:
            v = getattr(component, prop, None)
            if isinstance(v, (Component, list, tuple)):
                _ids(v, out)
    elif isinstance(component, (list, tuple)):
        for c in component:
            _ids(c, out)
    return out


@pytest.mark.parametrize("path", PATHS)
def test_page_renders(path):
    pathname, _, search = path.partition("?")
    page = A.render_page(pathname, "?" + search if search else "")
    assert _ids(page, set()) is not None


def test_workbench_every_tab_and_model():
    for m in data.model_keys():
        for tab in workbench.TABS:
            ids = _ids(workbench.layout({"model": m, "tab": tab}), set())
            assert "wb-layer" in ids and "wb-tabs" in ids


def test_callback_ids_exist_in_layouts():
    app = A.create_app()
    layout = app.layout() if callable(app.layout) else app.layout
    known = _ids(layout, set())
    for path in PATHS:
        p, _, s = path.partition("?")
        _ids(A.render_page(p, "?" + s if s else ""), known)
    for m in data.model_keys():
        for tab in workbench.TABS:
            _ids(workbench.layout({"model": m, "tab": tab}), known)
    missing = set()
    for key, cb in app.callback_map.items():
        deps = list(cb["inputs"]) + list(cb.get("state", []))
        for o in _outputs(key):
            cid = o.rsplit(".", 1)[0]
            if not cid.startswith("{"):
                deps.append({"id": cid})
        for d in deps:
            cid = d["id"]
            if isinstance(cid, str) and cid.startswith("{"):
                continue  # pattern-matching ids
            if isinstance(cid, dict):
                continue
            if cid not in known:
                missing.add(cid)
    assert not missing, f"callback ids not in any layout: {sorted(missing)}"


def test_no_output_registered_twice():
    app = A.create_app()
    counts = {}
    for key in app.callback_map:
        for part in (key[2:-2].split("...") if key.startswith("..") else [key]):
            if "@" in part:      # allow_duplicate outputs are suffixed with a hash
                continue
            counts[part] = counts.get(part, 0) + 1
    assert not [o for o, n in counts.items() if n > 1]


def test_server_routes():
    app = A.create_app()
    client = app.server.test_client()
    for path in ("/", "/workbench", "/methods/rotation", "/results",
                 "/_dash-layout", "/_dash-dependencies"):
        r = client.get(path)
        assert r.status_code == 200, path


def test_router_callback_over_http():
    app = A.create_app()
    client = app.server.test_client()
    deps = client.get("/_dash-dependencies").get_json()
    router = next(d for d in deps if d["output"].startswith("page.children"))
    body = {"output": router["output"], "outputs": {"id": "page", "property": "children"},
            "inputs": [{"id": "url", "property": "pathname", "value": "/methods/patching"}],
            "state": [{"id": "url", "property": "search", "value": ""}],
            "changedPropIds": ["url.pathname"]}
    r = client.post("/_dash-update-component", json=body)
    assert r.status_code == 200
    assert "patching" in r.get_data(as_text=True).lower()


def test_url_sync_arguments_in_order():
    """The clientside deep-link writer takes (model, board, layer, tab) positionally."""
    app = A.create_app()
    cb = next(v for k, v in app.callback_map.items() if "url-sync-dummy.data" in k)
    assert [i["id"] for i in cb["inputs"]] == ["wb-model", "wb-board", "wb-layer", "wb-tabs"]
