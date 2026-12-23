"""Pure figure builders: every one renders for every kind of board, and the toys
keep the invariants their text claims."""

import math

import numpy as np
import plotly.graph_objects as go
import pytest

from codenames.app.ui import data
from codenames.app.ui.figures import lens as F_lens
from codenames.app.ui.figures import patching as F_patch
from codenames.app.ui.figures import proximity as F_prox
from codenames.app.ui.figures import rotation as F_rot
from codenames.app.ui.figures import toys


def _boards(model, n=6):
    out = []
    for row in data.board_index():
        if data.board(model, row["row_id"]) is not None:
            out.append(data.board(model, row["row_id"]))
        if len(out) >= n:
            break
    return out


def _json(fig):
    assert isinstance(fig, go.Figure)
    fig.to_json()  # serialisable, as Dash needs it
    return fig


@pytest.mark.parametrize("mode", ["light", "dark"])
@pytest.mark.parametrize("model", ["mistral", "qwen", "llama"])
def test_board_figures_render(model, mode):
    if model not in data.model_keys():
        pytest.skip(f"{model} is not in this data source")
    info = data.model_info(model)
    agg = data.aggregates(model)
    peaks = info["peaks"]
    boards = _boards(model)
    assert boards
    for b in boards:
        for layer in (0, peaks[0], info["n_layers"]):
            _json(F_prox.cosine_bar(b, layer, mode))
            _json(F_prox.cosine_heatmap(b, layer, peaks, mode))
            _json(F_prox.target_rank(b, agg, layer, peaks, mode))
            _json(F_prox.angle_view(b, layer, mode))
            _json(F_prox.angle_view(b, layer, mode, zoom=False))
            if b.get("projection"):
                _json(F_prox.projection_map(b, layer, mode))
            if b.get("lens"):
                _json(F_lens.lens_rank(b, agg, layer, peaks, mode))
                for kind in b["lens"]:
                    _json(F_lens.lens_vs_cosine(b, layer, kind, mode))
            if b.get("patching"):
                for d in ("denoise", "noise"):
                    _json(F_patch.board_grid(b, d, layer, mode))
                    _json(F_patch.board_curves(b, agg.get("patching"), d, layer, peaks, mode))
            if b.get("rotation"):
                _json(F_rot.board_arms(b, layer, peaks, mode))
                for arm in b["rotation"]["arms"]:
                    _json(F_rot.angle_diagram(b, layer, arm, mode))
                assert F_rot.cos_table(b, layer)
        if b.get("rotation"):
            _json(F_rot.board_persistence(b, mode))
            _json(F_rot.board_cumulative(b, mode))


def test_cosine_bar_axis_fixed_across_layers():
    b = _boards("mistral", 1)[0]
    ranges = {tuple(F_prox.cosine_bar(b, l).layout.xaxis.range) for l in range(len(b["cosine"]))}
    assert len(ranges) == 1


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_aggregate_figures_render(mode):
    models = data.model_keys()
    aggs = {m: data.aggregates(m) for m in models}
    labels = {m: data.model_info(m)["short"] for m in models}
    peaks = {m: data.model_info(m)["peaks"] for m in models}
    _json(F_prox.geometry_curves(aggs, labels, mode, peaks=peaks))
    _json(F_prox.geometry_curves(aggs, labels, mode, normalise=True, peaks=peaks, show_margin=True))
    _json(F_lens.lens_curves(aggs, labels, mode))
    rot_aggs = {m: a for m, a in aggs.items() if a.get("rotation")}
    _json(F_rot.dose_curves(rot_aggs, labels, mode))
    for m, a in aggs.items():
        if a.get("patching"):
            for d in ("denoise", "noise"):
                _json(F_patch.aggregate_curves(a["patching"], d, peaks[m], mode))
        if a.get("rotation"):
            _json(F_rot.sweep_curves(a["rotation"], peaks[m], mode))
            _json(F_rot.cumulative_bars(a["rotation"], mode))
            _json(F_rot.persistence_curves(a["rotation"], mode))


def test_ld_number_line_patched_value():
    fig = F_patch.ld_number_line(4.0, -6.0, 0.25, "denoise", "hint")
    xs = [x for tr in fig.data for x in (tr.x or ()) if x is not None]
    assert min(xs) == pytest.approx(-6.0) and max(xs) == pytest.approx(4.0)
    assert any(x == pytest.approx(-6.0 + 0.25 * 10.0) for x in xs)  # restore: corrupt + e * LD gap
    _json(F_patch.ld_number_line(4.0, -6.0, None, "noise", "hint"))


def test_rotation_toy_invariants():
    theta, phi, norm = [20, 35, 50, 70], [0, 90, 180, 270], [1.0, 1.2, 0.8, 1.1]
    st = toys.rotation_toy_state(theta, phi, norm, alpha=1.0)
    eq = [s["cos_eq"] for s in st]
    assert max(eq) - min(eq) < 1e-9                                       # equalise: all cosines equal
    for s in st:
        assert s["cos_disp"] == pytest.approx(s["cos"], abs=1e-9)  # control: cosine unchanged
        assert s["d_disp"] == pytest.approx(s["d_eq"], rel=1e-6)    # same distance moved
    half = toys.rotation_toy_state(theta, phi, norm, alpha=0.5)
    for s, h in zip(st, half):
        assert h["cos_eq"] == pytest.approx(0.5 * s["cos"] + 0.5 * s["cos_eq"], abs=1e-9)
    _json(toys.rotation_toy(theta, phi, norm, 0.7))


def test_other_toys():
    st = toys.proximity_toy_stats([10, 30, 50, 70], 0.0)
    assert st and all(math.isfinite(v) for v in st.values() if isinstance(v, float))
    _json(toys.proximity_toy([10, 30, 50, 70], 0.6))
    g = toys.patching_toy_grid(5)
    assert np.all(np.isfinite(g))
    _json(toys.patching_toy(5, "hint", 3))
    n = toys.patching_toy_numbers(5, "hint", 3)
    assert n
    lg = toys.lens_toy_logits(0.5, 40)
    assert lg
    _json(toys.lens_toy(0.5, 40))
    for mode in ("light", "dark"):
        _json(toys.pipeline_diagram(mode))
