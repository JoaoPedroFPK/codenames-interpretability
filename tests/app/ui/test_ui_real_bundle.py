"""The real-bundle adapter (``codenames.app.ui.real``) gives the same view model
as the mock, and every page and board renders on it. Skipped when no bundle
has been built (``make app-data``; or point ``CODENAMES_APP_DATA`` at one)."""

import pytest

from codenames.app.ui import data, mock

from .conftest import real_bundle_present
from .test_ui_figures import test_aggregate_figures_render, test_board_figures_render  # noqa: F401

pytestmark = pytest.mark.skipif(not real_bundle_present(), reason="no workbench bundle built")


@pytest.fixture(autouse=True)
def mock_source(monkeypatch):  # overrides the package-wide mock fixture
    monkeypatch.delenv("CN_APP_SOURCE", raising=False)
    data.reset()
    assert not data.is_mock()
    yield
    data.reset()


def _keys_missing(ref, got, path=""):
    """Keys the mock's dict has that the real one lacks (recursing into dicts
    both have; values that are None on either side are not compared)."""
    out = []
    if isinstance(ref, dict) and isinstance(got, dict):
        for k, v in ref.items():
            if str(k).isdigit():
                continue  # layer-keyed entries differ by model (each has its own peaks)
            if k not in got:
                out.append(path + str(k))
            elif v is not None and got[k] is not None and isinstance(v, dict) and not k.isdigit():
                out += _keys_missing(v, got[k], f"{path}{k}.")
    return out


def test_manifest_and_aggregates_shape():
    man = data.manifest()
    assert set(mock.manifest()) - {"source"} <= set(man)
    assert set(mock.manifest()["samples"]) <= set(man["samples"])
    ref = mock.manifest()["models"][0]
    for m in man["models"]:
        assert not _keys_missing(ref, m), m["key"]
        agg = data.aggregates(m["key"])
        assert len(agg["layers"]) == m["n_layers"] + 1
        ref_agg = mock.aggregates("mistral")
        missing = [k for k in _keys_missing(ref_agg, agg)
                   if not k.startswith(("patching.denoise.", "patching.noise."))]  # roles differ by run
        assert not missing, (m["key"], missing)


def test_boards_shape_and_orientation():
    ref = mock.board("mistral", 0)
    n = 0
    for m in data.model_keys():
        L = data.model_info(m)["n_layers"]
        for row in data.board_index():
            if not row["models"].get(m, {}).get("has", {}).get("board"):
                continue
            b = data.board(m, row["row_id"])
            assert b is not None
            assert not [k for k in ref if k not in b]
            assert len(b["cosine"]) == L + 1 and len(b["cosine"][0]) == len(b["candidates"])
            if b.get("lens"):
                assert len(b["lens"]["raw"]) == L + 1
            if b.get("projection"):
                assert len(b["projection"]["points"]) == L + 1
                assert len(b["projection"]["points"][0]) == len(b["candidates"]) + 1
            if b.get("rotation"):
                assert set(b["rotation"]["arms"]) >= {"equalise", "swap", "hold_target"}
            n += 1
    assert n


def test_pages_render_on_real_data():
    from codenames.app.ui import app as A
    from codenames.app.ui.pages import methods, workbench
    for path in ["/", "/results"] + [f"/methods/{k}" for k in methods.METHOD_KEYS]:
        A.render_page(path, "")
    for m in data.model_keys():
        for tab in workbench.TABS:
            workbench.layout({"model": m, "tab": tab})


def test_default_board_falls_back_when_model_lacks_board():
    """A board id carried over from another model (URL or model switch) is kept only if
    the new model has that board; otherwise the model's own default is used."""
    from codenames.app.ui import data
    from codenames.app.ui.pages import workbench as wb
    models = data.model_keys()
    sizes = {m: sum(1 for b in data.board_index() if b["models"].get(m, {}).get("has", {}).get("board"))
             for m in models}
    small, big = min(sizes, key=sizes.get), max(sizes, key=sizes.get)
    missing = next(int(b["row_id"]) for b in data.board_index()
                   if b["models"].get(big, {}).get("has", {}).get("board")
                   and not b["models"].get(small, {}).get("has", {}).get("board"))
    assert wb.default_board(big, {"board": str(missing)}) == missing
    got = wb.default_board(small, {"board": str(missing)})
    assert got != missing and wb._has_board(small, got)
