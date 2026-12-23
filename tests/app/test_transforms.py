"""Transforms behind the workbench bundle, on small synthetic fixtures."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from codenames.app import transforms as T
from codenames.lens.apply import Readout, compute_scores
from codenames.lens.readout import rank_from_scores
from codenames.lens.tuned import TunedLens


# --- rounding / JSON --------------------------------------------------------

def test_rnd_maps_nonfinite_to_none_and_numpy_to_python():
    assert T.rnd(float("nan")) is None
    assert T.rnd(np.inf) is None
    assert T.rnd(np.float32(0.123456), 3) == 0.123
    assert T.rnd(np.int64(7)) == 7 and isinstance(T.rnd(np.int64(7)), int)
    assert T.rnd(np.bool_(True)) is True
    assert T.rnd(-0.00001, 3) == 0.0


def test_jsonable_output_serialises_without_nan():
    obj = {"a": np.array([1.0, np.nan]), "b": [np.float64(2.5), None], 3: np.bool_(False)}
    text = json.dumps(T.jsonable(obj), allow_nan=False)
    assert json.loads(text) == {"a": [1.0, None], "b": [2.5, None], "3": False}


# --- projection ---------------------------------------------------------------

def _random_board(L=4, n=6, d=12, seed=0):
    rng = np.random.default_rng(seed)
    hint = rng.normal(size=(L, d)) + 2.0
    cands = rng.normal(size=(L, n, d)) + 2.0
    return hint, cands


def test_projection_radius_is_the_angle_to_the_hint():
    hint, cands = _random_board()
    out = T.hint_polar_projection(hint, cands)
    cos = np.einsum("lnd,ld->ln", cands / np.linalg.norm(cands, axis=-1, keepdims=True),
                    hint / np.linalg.norm(hint, axis=-1, keepdims=True))
    np.testing.assert_allclose(np.linalg.norm(out["xy"], axis=-1),
                               np.degrees(np.arccos(cos)), atol=1e-9)
    assert np.all((out["explained"] > 0) & (out["explained"] <= 1 + 1e-12))


def test_projection_cos_override_sets_the_radius():
    hint, cands = _random_board()
    cos = np.full(cands.shape[:2], 0.5)
    out = T.hint_polar_projection(hint, cands, cos=cos)
    np.testing.assert_allclose(np.linalg.norm(out["xy"], axis=-1), 60.0, atol=1e-9)


def test_projection_is_stable_when_a_layer_repeats():
    """Procrustes alignment: an identical layer must land on the identical
    picture, whatever sign/rotation the SVD happened to return."""
    hint, cands = _random_board(L=1)
    hint2 = np.concatenate([hint, hint, -(-hint)])
    cands2 = np.concatenate([cands, cands, cands])
    out = T.hint_polar_projection(hint2, cands2)
    np.testing.assert_allclose(out["xy"][1], out["xy"][0], atol=1e-9)
    np.testing.assert_allclose(out["xy"][2], out["xy"][0], atol=1e-9)


def test_projection_exact_when_residuals_are_planar():
    """With every candidate in span(hint, e1, e2) the azimuths are exact:
    the angle between two candidates' azimuth directions equals the angle
    between their orthogonal components."""
    d = 8
    h = np.zeros(d); h[0] = 1.0
    angs = np.array([10.0, 50.0, 120.0, 200.0])
    thetas = np.array([20.0, 35.0, 50.0, 65.0])
    c = np.zeros((len(angs), d))
    for i, (a, t) in enumerate(zip(np.radians(angs), np.radians(thetas))):
        c[i, 0] = np.cos(t)
        c[i, 1] = np.sin(t) * np.cos(a)
        c[i, 2] = np.sin(t) * np.sin(a)
    out = T.hint_polar_projection(h[None], c[None])
    xy = out["xy"][0]
    got = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
    diffs = (np.diff(got) + 360) % 360
    expected = (np.diff(angs) + 360) % 360
    # orientation may be mirrored by the arbitrary basis
    assert np.allclose(diffs, expected, atol=1e-6) or np.allclose((360 - diffs) % 360, expected, atol=1e-6)
    assert out["explained"][0] == pytest.approx(1.0)


# --- geometry -------------------------------------------------------------------

def _metrics():
    rows = []
    data = {  # row_id -> {layer: [(word, type, cos)]}
        1: {0: [("a", "target", .9), ("b", "tan", .5), ("c", "black", .1)],
            1: [("a", "target", .2), ("b", "tan", .5), ("c", "black", .1)]},
        2: {0: [("x", "tan", .7), ("y", "target", .6), ("z", "tan", .1)],
            1: [("x", "tan", .1), ("y", "target", .6), ("z", "tan", .2)]},
    }
    for rid, layers in data.items():
        for layer, words in layers.items():
            order = sorted(words, key=lambda w: -w[2])
            for w, t, c in words:
                rows.append({"row_id": rid, "layer": layer, "word": w, "word_type": t,
                             "cosine_to_hint_mean": c,
                             "rank_mean": float([o[0] for o in order].index(w) + 1)})
    return pd.DataFrame(rows)


def test_geometry_curves_top1_and_margin():
    g = T.geometry_curves(_metrics(), n_boot=50)
    assert g["layer"] == [0, 1]
    assert g["top1"] == [0.5, 0.5]
    # margin: turn 1 L0 .9 - .3 = .6, turn 2 L0 .6 - .4 = .2 -> mean .4
    assert g["margin"][0] == pytest.approx(0.4)
    assert g["top1_lo"][0] <= g["top1"][0] <= g["top1_hi"][0]


def test_board_geometry_aligns_with_candidates_and_layers():
    m = _metrics()
    bg = T.board_geometry(m[m.row_id == 1], ["a", "b", "c"], ["a"], [0, 1])
    assert bg["cos"].shape == (3, 2)
    assert bg["cos"][0].tolist() == [0.9, 0.2]
    assert bg["target_best_rank"].tolist() == [1.0, 2.0]
    assert bg["top1_word"] == ["a", "b"]


# --- lens -------------------------------------------------------------------------

class FakeTokenizer:
    _vocab = {"spring": 1, "bond": 2, "cycle": 3, "point": 4}

    def encode(self, text, add_special_tokens=False):
        word = text.strip()
        base = self._vocab.get(word.lower(), 0)
        # capitalised and spaced variants get their own ids, as real tokenizers do
        return [base + 10 * (word != word.lower()) + 20 * text.startswith(" ")]


def _lens_fixture(tmp_path, L=2, d=6, V=40, seed=3):
    rng = np.random.default_rng(seed)
    hidden = rng.standard_normal((3, L + 1, d)).astype(np.float16)
    path = str(tmp_path / "hidden.npy")
    np.save(path, hidden)
    index = pd.DataFrame({"board_idx": [0, 1, 2], "row_id": [10, 11, 12],
                          "ok": [True, False, True]})
    df = pd.DataFrame({
        "row_id": [10, 11, 12],
        "targets": [["spring"], ["bond"], ["cycle"]],
        "black": [["bond"], ["spring"], ["point"]],
        "tan": [["cycle", "point"]] * 3,
        "candidates": [["bond", "cycle", "point", "spring"]] * 3,
    })
    ro = Readout(norm_weight=rng.uniform(0.5, 3.0, d).astype(np.float32),
                 lm_head=rng.standard_normal((V, d)).astype(np.float16), eps=1e-6)
    return path, hidden, index, df, ro


@pytest.mark.parametrize("tuned", [False, True])
def test_vectorised_scores_match_compute_scores(tmp_path, tuned):
    path, hidden, index, df, ro = _lens_fixture(tmp_path)
    L1, d = hidden.shape[1], hidden.shape[2]
    rng = np.random.default_rng(9)
    tl = (TunedLens(A=(np.eye(d) + 0.1 * rng.standard_normal((L1 - 1, d, d))).astype(np.float32),
                    b=rng.standard_normal((L1 - 1, d)).astype(np.float32)) if tuned else None)
    tok = FakeTokenizer()
    ref = compute_scores(path, index, df, tok, ro, "x", translators=tl)
    rows = [10, 12]
    tables = T.CandidateTables(tok, {r: df.set_index("row_id").loc[r, "candidates"] for r in rows})
    block = lambda i0, i1: hidden[[0, 2]][i0:i1].astype(np.float32)
    mine = T.score_boards(block, rows, tables, ro, L1, tl, chunk=1)
    for r in rows:
        for layer in range(L1):
            g = ref[(ref.row_id == r) & (ref.layer == layer)].set_index("word")
            cands = df.set_index("row_id").loc[r, "candidates"]
            np.testing.assert_allclose(mine[r][:, layer], g.loc[cands, "score"].to_numpy(), rtol=1e-5, atol=1e-5)
            assert T.ranks_from_scores(mine[r][:, layer]).tolist() == g.loc[cands, "rank"].tolist()


def test_ranks_match_rank_from_scores_with_ties_and_nan():
    rng = np.random.default_rng(1)
    for _ in range(50):
        s = rng.integers(0, 4, size=7).astype(float)
        s[rng.random(7) < 0.2] = np.nan
        words = [f"w{i}" for i in range(7)]
        ref = rank_from_scores(dict(zip(words, s)))
        assert T.ranks_from_scores(s).tolist() == [ref[w] for w in words]


def test_top_vocab_matches_full_argsort():
    rng = np.random.default_rng(2)
    d, V = 5, 103
    ro = Readout(norm_weight=np.ones(d, np.float32), lm_head=rng.standard_normal((V, d)).astype(np.float16),
                 eps=1e-6)
    H = rng.standard_normal((4, d)).astype(np.float32)
    for layer, n_states in ((0, 3), (2, 3)):
        ids, vals = T.top_vocab(H, ro, layer, n_states, k=5, chunk=17)
        full = T.lens_logits(H, ro.lm_head, ro, layer, n_states)
        np.testing.assert_array_equal(ids, np.argsort(-full, axis=1, kind="stable")[:, :5])
        np.testing.assert_allclose(vals, np.sort(full, axis=1)[:, ::-1][:, :5], rtol=1e-6)


# --- rotation summaries ---------------------------------------------------------

def test_per_turn_share_and_degenerate_denominator():
    s = T.per_turn_share([10.0, 1.0, 5.0], [-6.0, 1.0, 1.0], [9.0, 0.0, np.nan])
    assert s[0] == pytest.approx(1 / 16)
    assert math.isnan(s[1]) and math.isnan(s[2])


def _rot_frame(moved_disp=1.0):
    rows = []
    for rid in (1, 2):
        for arm, mv in (("equalise", 1.0), ("displacement", moved_disp)):
            row = {"row_id": rid, "layer": 5, "alpha": 1.0, "arm": arm, "moved_total": mv * rid}
            for h, lyr in zip(T.HORIZONS, (6, 7, 9, 32)):
                row[f"persist_{h}_layer"] = lyr
                for sfx, base in (("", 0.02), ("_clean", 0.04)):
                    row[f"cos_spread_{h}{sfx}"] = base
                    row[f"target_top1_{h}{sfx}"] = rid == 1
                    row[f"cos_target_{h}{sfx}"] = 0.5
                    row[f"cos_pool_mean_{h}{sfx}"] = 0.4
                    row[f"cos_donor_{h}{sfx}"] = 0.45
            rows.append(row)
    return pd.DataFrame(rows)


def test_cumulative_control_validity():
    ok, why = T.cumulative_control_valid(_rot_frame(1.0))
    assert ok and "1" in why
    bad, _ = T.cumulative_control_valid(_rot_frame(3.0))
    assert not bad
    missing, why = T.cumulative_control_valid(_rot_frame().drop(columns=["moved_total"]))
    assert not missing and "NOT a valid control" in why


def test_persistence_summary_means():
    rows = T.persistence_summary(_rot_frame())
    eq = next(r for r in rows if r["arm"] == "equalise")
    assert eq["horizon"] == list(T.HORIZONS)
    assert eq["spread"] == [0.02] * 4 and eq["spread_clean"] == [0.04] * 4
    assert eq["target_top1"] == [0.5] * 4
    assert eq["target_advantage"][0] == pytest.approx(0.1)
    assert eq["horizon_layer"] == [6, 7, 9, 32]
    assert T.persistence_summary(pd.DataFrame({"layer": [1]})) == []
