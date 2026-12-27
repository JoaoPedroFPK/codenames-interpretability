"""Equalise: the cumulative mode and the downstream persistence columns.

Review objection: rotating the candidate spans at ONE layer l leaves every
position after the candidates (question, scaffold, p_read) having already read
the unrotated candidates at all layers below l, and the blocks after l may
rebuild the advantage. The cumulative mode re-imposes each arm at every block
output from l to the last; the persistence columns show, for a single-layer
run, whether the equalised geometry survives l+1, l+2, l+4 and the top state.
"""

import numpy as np
import pandas as pd
import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer

from codenames.causal import runner
from codenames.causal.grid import grid_role_positions, run_grid_stage
from codenames.causal.stages import EQUALISE_ARMS, run_equalise_stage
from codenames.cli import build_parser

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"   # 2 blocks: states 0..2

OLD_COLUMNS = {"row_id", "layer", "arm", "alpha", "n_candidates", "ld_clean",
               "ld_corrupt", "ld_intervened", "cos_target_before", "cos_target_after",
               "cos_donor_before", "cos_donor_after", "cos_pool_mean_before"}


@pytest.fixture(scope="module")
def tiny():
    model = AutoModelForCausalLM.from_pretrained(TINY)
    model.eval()
    tok = AutoTokenizer.from_pretrained(TINY)
    return model, tok


def _frame():
    return pd.DataFrame([
        {"row_id": 1, "output": "water", "targets": ["sea"], "black": ["moon"],
         "tan": ["ship"], "candidates": ["moon", "sea", "ship"]},
        {"row_id": 2, "output": "rocket", "targets": ["moon"], "black": ["sea"],
         "tan": ["ship"], "candidates": ["moon", "sea", "ship", "castle", "engine"]},
        {"row_id": 3, "output": "harbour", "targets": ["ship"], "black": ["sea"],
         "tan": ["moon"], "candidates": ["moon", "sea", "ship", "anchor"]},
    ])


def _run(tiny, **kw):
    model, tok = tiny
    return run_equalise_stage(model=model, tokenizer=tok, df_sample=_frame(),
                              chat_template_strategy="chatml", mode="no_social",
                              seed=2026, **kw)


# --- persistence (single-layer mode) --------------------------------------------

def test_old_columns_are_kept_and_persistence_columns_added(tiny):
    out = _run(tiny, layers=[0, 1], alphas=(1.0,))
    assert OLD_COLUMNS <= set(out.columns)
    for h in ("p1", "p2", "p4", "final"):
        for name in ("cos_target", "cos_donor", "cos_pool_mean", "cos_spread", "target_top1"):
            assert f"{name}_{h}" in out.columns and f"{name}_{h}_clean" in out.columns
        assert f"persist_{h}_layer" in out.columns
    assert not out["cumulative"].any()
    assert (out["layer_last"] == out["layer"]).all()


def test_horizons_name_their_layer_and_are_nan_past_the_top(tiny):
    out = _run(tiny, layers=[0, 1], alphas=(1.0,))
    at0 = out[out["layer"] == 0].iloc[0]
    assert at0["persist_p1_layer"] == 1 and at0["persist_p2_layer"] == 2
    assert np.isnan(at0["persist_p4_layer"]) and np.isnan(at0["cos_target_p4"])
    assert (out["persist_final_layer"] == 2).all()


def test_alpha_zero_leaves_the_downstream_geometry_clean(tiny):
    out = _run(tiny, layers=[0], alphas=(0.0,))
    for h in ("p1", "p2", "final"):
        np.testing.assert_allclose(out[f"cos_target_{h}"], out[f"cos_target_{h}_clean"],
                                   atol=1e-5)


def test_single_layer_rotation_moves_the_next_layers_geometry(tiny):
    out = _run(tiny, layers=[0], alphas=(1.0,))
    eq = out[out["arm"] == "equalise"]
    assert (eq["cos_target_p1"] - eq["cos_target_p1_clean"]).abs().max() > 1e-4


# --- cumulative mode -------------------------------------------------------------

def test_cumulative_hooks_every_block_output_from_the_start_layer(tiny):
    out = _run(tiny, layers=[0, 1], alphas=(1.0,), cumulative=True)
    assert out["cumulative"].all()
    assert (out["layer_last"] == 1).all()          # last block output; 2 is the post-norm top
    assert set(out["arm"]) == set(EQUALISE_ARMS)
    num = out[["ld_intervened", "cos_target_p1", "cos_spread_p1"]].to_numpy(dtype=float)
    assert np.isfinite(num).all()


def test_cumulative_equalise_holds_the_geometry_downstream(tiny):
    single = _run(tiny, layers=[0], alphas=(1.0,))
    cum = _run(tiny, layers=[0], alphas=(1.0,), cumulative=True)
    s = single[single["arm"] == "equalise"].set_index("row_id")
    c = cum[cum["arm"] == "equalise"].set_index("row_id")
    # re-imposed at layer 1, the spread there is ~0 (all cosines equal)...
    assert (c["cos_spread_p1"] < 1e-4).all()
    # ...where the single-layer run let the next block rebuild some of it
    assert (s["cos_spread_p1"] > c["cos_spread_p1"]).all()


def test_cumulative_from_the_last_block_equals_the_single_layer_run(tiny):
    # One hooked layer: the dynamic hook must reproduce the precomputed patch.
    single = _run(tiny, layers=[1], alphas=(0.5, 1.0))
    cum = _run(tiny, layers=[1], alphas=(0.5, 1.0), cumulative=True)
    key = ["row_id", "layer", "arm", "alpha"]
    a = single.sort_values(key).reset_index(drop=True)
    b = cum.sort_values(key).reset_index(drop=True)
    np.testing.assert_allclose(a["ld_intervened"], b["ld_intervened"], atol=1e-4)


def test_cumulative_alpha_zero_is_the_identity(tiny):
    out = _run(tiny, layers=[0], alphas=(0.0,), cumulative=True)
    np.testing.assert_allclose(out["ld_intervened"], out["ld_clean"], atol=1e-4)


def test_cumulative_displacement_keeps_the_cosines_it_finds(tiny):
    out = _run(tiny, layers=[0], alphas=(1.0,), cumulative=True)
    d = out[out["arm"] == "displacement"]
    np.testing.assert_allclose(d["cos_target_after"], d["cos_target_before"], atol=1e-6)


# --- CLI ------------------------------------------------------------------------

def _steer_args(*extra):
    return build_parser().parse_args([
        "causal-steer", "--model", "mistral", "--dataset", "/d.csv",
        "--output-dir", "/o", "--intervention", "equalise", *extra])


def test_cumulative_flag_and_default_name():
    args = _steer_args("--layers", "5,7,12,23", "--alphas", "1", "--cumulative")
    assert args.cumulative
    assert runner.default_steer_suffix(args) == "L5-7-12-23_a1_cum"
    plain = _steer_args("--layers", "5,7,12,23", "--alphas", "1")
    assert runner.default_steer_suffix(plain) == "L5-7-12-23_a1"


# --- D: the all-candidates ceiling role --------------------------------------------

def test_cand_all_is_every_candidate_token():
    by_role = {"hint": [2], "cand_target": [7], "cand_donor": [4],
               "cand_other": [9, 10, 12], "final": [15]}
    out = grid_role_positions(by_role, 15, ("cand_all",))
    assert out["cand_all"] == [4, 7, 9, 10, 12]


def test_untested_grid_runs_in_the_noise_direction_with_its_own_files(tiny, tmp_path,
                                                                      monkeypatch):
    model, tok = tiny
    monkeypatch.setattr(runner, "_load_model", lambda key: (
        model, tok, {"chat_template_strategy": "chatml", "num_layers": 2,
                     "hidden_dim": 8}))
    rows = [{"output": h, "targets": str(t), "black": str(b), "tan": str(n)}
            for h, t, b, n in [("orbit", ["MOON"], ["SEA"], ["SHIP", "ANCHOR"]),
                               ("harbour", ["SHIP"], ["MOON"], ["SEA", "NIGHT"]),
                               ("dark", ["NIGHT"], ["MOON"], ["SEA", "SHIP"])]]
    data = tmp_path / "d.csv"
    pd.DataFrame(rows).to_csv(data, index=False)
    out = tmp_path / "o"
    argv = ["causal-patch", "--model", "qwen", "--output-dir", str(out), "--dataset",
            str(data), "--condition", "no_social", "--pilot-n", "0", "--grid",
            "--roles", "untested", "--null-exclude-roles", "grid", "--layers", "0,1",
            "--window-widths", "1", "--batch-size", "4", "--direction", "noise",
            "--output-suffix", "untested"]
    assert runner.cmd_patch(build_parser().parse_args(argv)) == 0
    grid = pd.read_parquet(
        out / "qwen_causal_effects_grid_counterfactual_untested_no_social_noise.parquet")
    assert "cand_all" in set(grid["role"]) and (grid["direction"] == "noise").all()
    assert (out / "qwen_causal_nulls_counterfactual_untested_no_social_noise.parquet").exists()
    assert not (out / "qwen_causal_effects_grid_counterfactual_untested_no_social.parquet").exists()


def test_cumulative_displacement_moves_as_far_as_equalise_did(tiny):
    # The control replays the distances equalise moved, layer by layer, on its
    # own trajectory; recomputing "what equalise would do" on states it never
    # equalises would make a full-size move at every layer instead.
    cum = _run(tiny, layers=[0], alphas=(1.0,), cumulative=True)
    moved = cum.pivot_table(index="row_id", columns="arm", values="moved_total")
    np.testing.assert_allclose(moved["displacement"], moved["equalise"], rtol=1e-3)


def test_single_layer_displacement_moves_as_far_as_equalise(tiny):
    out = _run(tiny, layers=[1], alphas=(1.0,))
    moved = out.pivot_table(index="row_id", columns="arm", values="moved_total")
    np.testing.assert_allclose(moved["displacement"], moved["equalise"], rtol=1e-6)


# --- batched arms: one forward per (turn, layer, alpha) ----------------------------

def _assert_same(batched, unbatched):
    key = ["row_id", "layer", "arm", "alpha"]
    assert list(batched.columns) == list(unbatched.columns)
    pd.testing.assert_frame_equal(batched[key], unbatched[key])   # same rows, same order
    for column in batched.columns:
        if column.startswith("target_top1"):
            # A bool over cosines that equalise makes equal to ~1e-9: compare
            # it only where the cosines are actually separated.
            spread = unbatched[column.replace("target_top1", "cos_spread")]
            separated = spread.to_numpy(dtype=float) > 1e-6
            assert (batched.loc[separated, column] == unbatched.loc[separated, column]).all()
        elif batched[column].dtype.kind in "fi":
            np.testing.assert_allclose(batched[column].to_numpy(dtype=float),
                                       unbatched[column].to_numpy(dtype=float),
                                       atol=1e-5, rtol=0, equal_nan=True, err_msg=column)
        elif column.startswith("cand_logits"):     # one list of scores per row
            np.testing.assert_allclose(np.concatenate(batched[column].tolist()),
                                       np.concatenate(unbatched[column].tolist()),
                                       atol=1e-5, rtol=0, err_msg=column)
        else:
            assert (batched[column].map(repr) == unbatched[column].map(repr)).all(), column


@pytest.mark.parametrize("cumulative", [False, True])
def test_batched_arms_reproduce_one_forward_per_arm(tiny, cumulative):
    kw = dict(layers=[0, 1, 2], alphas=(0.5, 1.0), cumulative=cumulative)
    batched = _run(tiny, batch_arms=True, **kw)
    unbatched = _run(tiny, batch_arms=False, **kw)
    per_turn = 3 * 2 * len(EQUALISE_ARMS)        # layers x alphas x arms
    assert len(batched) >= 2 * per_turn and len(batched) % per_turn == 0
    _assert_same(batched, unbatched)


@pytest.mark.parametrize("cumulative", [False, True])
def test_batched_alpha_zero_is_still_the_identity(tiny, cumulative):
    out = _run(tiny, layers=[0, 1], alphas=(0.0,), cumulative=cumulative, batch_arms=True)
    np.testing.assert_allclose(out["ld_intervened"], out["ld_clean"], atol=1e-5)
    for h in ("p1", "final"):
        np.testing.assert_allclose(out[f"cos_target_{h}"], out[f"cos_target_{h}_clean"],
                                   atol=1e-5)
