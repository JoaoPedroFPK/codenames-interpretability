"""Grid run on the prompt positions the original grid never patched.

The original ``causal-patch --grid --roles all`` patched hint, the two
contrast candidates and the answer positions. A reviewer asks whether the
answer sits at the end of the candidate list (the newline that closes it, the
question, the chat template's closing tokens) while the cosine curve is in
its trough. That needs (i) a second grid run on those roles that cannot
overwrite or resume from the first, (ii) the same random-site pool, and
(iii) an analysis that merges the two by (turn, layer, role).
"""

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from codenames.causal import runner
from codenames.causal.analysis import analyze_grid
from codenames.causal.basis import (
    ROLE_INDEX,
    ROLES,
    end_of_list_positions,
    role_of_each_token,
)
from codenames.causal.grid import (
    GRID_NULL_EXCLUDE,
    GRID_ROLES,
    UNTESTED_ROLES,
    grid_role_positions,
    merge_grid_runs,
    parse_null_exclude,
    parse_roles,
    random_site_positions,
    run_grid_stage,
)
from codenames.cli import build_parser
from codenames.prompts import build_prompt

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
CANDS = ["moon", "sea", "ship", "ice cream", "ice"]


@pytest.fixture(scope="module")
def tiny():
    model = AutoModelForCausalLM.from_pretrained(TINY)
    model.eval()
    tok = AutoTokenizer.from_pretrained(TINY)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def _frame():
    return pd.DataFrame([
        {"row_id": 1, "output": "water", "targets": ["sea"], "black": ["moon"],
         "tan": ["ship"], "candidates": ["moon", "sea"]},
        {"row_id": 2, "output": "rocket", "targets": ["moon"], "black": ["sea"],
         "tan": ["ship"], "candidates": ["moon", "sea", "ship", "castle",
                                         "engine", "telescope"]},
        {"row_id": 3, "output": "harbour", "targets": ["ship"], "black": ["sea"],
         "tan": ["moon"], "candidates": ["moon", "sea", "ship", "anchor"]},
    ])


# --- basis: the end-of-list cuts ----------------------------------------------

@pytest.mark.parametrize("strategy", ["chatml", "raw"])
def test_list_end_is_the_token_right_after_the_last_candidate(tiny, strategy):
    _, tok = tiny
    prompt, _ = build_prompt(hint="water", candidates=CANDS, giver_features={},
                             use_social_context=False, tokenizer=tok,
                             chat_template_strategy=strategy)
    roles = role_of_each_token(tok, prompt, hint="water", candidates=CANDS,
                               clean_target="sea", donor_target="moon")
    cut = end_of_list_positions(tok, prompt, hint="water", candidates=CANDS)
    cand_idx = {ROLE_INDEX[r] for r in ("cand_target", "cand_donor", "cand_other")}
    last_cand = max(i for i, r in enumerate(roles) if r in cand_idx)
    assert cut["list_end"] == [last_cand + 1]
    assert ROLES[roles[last_cand + 1]] == "question"


def test_question_tail_is_the_template_closing_tokens(tiny):
    _, tok = tiny
    prompt, _ = build_prompt(hint="water", candidates=CANDS, giver_features={},
                             use_social_context=False, tokenizer=tok,
                             chat_template_strategy="chatml")
    ids = tok(prompt)["input_ids"]
    roles = role_of_each_token(tok, prompt, hint="water", candidates=CANDS,
                               clean_target="sea", donor_target="moon")
    tail = end_of_list_positions(tok, prompt, hint="water", candidates=CANDS)["question_tail"]
    assert tail[-1] == len(ids) - 2                      # stops before the generating position
    assert all(ROLES[roles[p]] == "question" for p in tail)
    assert tok.decode([ids[tail[0]]]) == "<|im_end|>"
    assert "assistant" in tok.decode([ids[p] for p in tail])


def test_raw_prompt_has_no_question_tail(tiny):
    _, tok = tiny
    prompt, _ = build_prompt(hint="water", candidates=CANDS, giver_features={},
                             use_social_context=False, tokenizer=tok,
                             chat_template_strategy="raw")
    assert "question_tail" not in end_of_list_positions(
        tok, prompt, hint="water", candidates=CANDS)


def test_end_of_list_roles_leave_the_scan_axis_alone():
    # ROLES is the scan grid's column axis; saved .npy scans index into it.
    assert ROLES == ("prefix", "hint", "post_hint", "list_scaffold", "cand_target",
                     "cand_donor", "cand_other", "question", "final", "generation")


# --- role and null parsing ------------------------------------------------------

def test_untested_alias_is_the_complement_of_the_original_grid():
    assert parse_roles("untested") == UNTESTED_ROLES
    assert not set(UNTESTED_ROLES) & set(GRID_ROLES)
    assert "prefix" not in UNTESTED_ROLES      # a no-op under causal masking
    assert parse_roles("list_end,question_tail") == ("list_end", "question_tail")


def test_null_exclude_parsing():
    assert parse_null_exclude("tested") is None
    assert parse_null_exclude(None) is None
    assert parse_null_exclude("grid") == GRID_NULL_EXCLUDE
    assert parse_null_exclude("hint,final") == ("hint", "final")
    with pytest.raises(ValueError, match="p_read"):
        parse_null_exclude("p_read")           # derived, not a base role


def test_grid_null_pool_is_the_original_grids_pool():
    # The base roles behind GRID_ROLES: what the original run kept out of its pool.
    assert set(GRID_NULL_EXCLUDE) == set(GRID_ROLES) - {"p_read", "scaffold"}


def test_end_of_list_positions_feed_the_derived_roles():
    by_role = {"question": [9, 10, 11, 12], "final": [13]}
    out = grid_role_positions(by_role, 13, ("list_end", "question_tail", "question"),
                              {"list_end": [9], "question_tail": [11, 12]})
    assert out == {"list_end": [9], "question_tail": [11, 12], "question": [9, 10, 11, 12]}
    assert grid_role_positions(by_role, 13, ("list_end",), None) == {}


def test_random_site_never_contains_the_sites_it_is_matched_to():
    by_role = {"prefix": [0, 1], "hint": [2], "question": [3, 4, 5, 6], "final": [7]}
    for seed in range(20):
        picked = random_site_positions(by_role, p_read=7, tested_roles=GRID_NULL_EXCLUDE,
                                       k=1, rng=np.random.default_rng(seed),
                                       exclude_positions=[3])
        assert picked and picked[0] in {0, 1, 4, 5, 6}


# --- stage ----------------------------------------------------------------------

def _common(tiny, **kw):
    model, tok = tiny
    return dict(model=model, tokenizer=tok, df_sample=_frame(),
                chat_template_strategy="chatml", mode="no_social", seed=2026, **kw)


def test_untested_grid_measures_every_new_role(tiny):
    grid, nulls = run_grid_stage(**_common(tiny), roles=UNTESTED_ROLES, layers="0,2",
                                 null_exclude_roles=GRID_NULL_EXCLUDE)
    assert set(grid["role"]) == set(UNTESTED_ROLES)
    finite = grid[np.isfinite(grid["effect"])]
    assert set(finite["role"]) == set(UNTESTED_ROLES)
    one_tok = grid[grid["role"] == "list_end"]
    assert (one_tok["n_positions"] == 1).all()
    assert len(nulls) and (nulls["role"] == "random_site").all()


def test_fixed_pool_reproduces_the_original_null_for_the_original_roles(tiny):
    # For the original roles, 'grid' excludes exactly what 'tested' did, so
    # the draws (and the nulls) are identical: the new option cannot have
    # changed what the original grid measured.
    _, nulls_a = run_grid_stage(**_common(tiny), roles=GRID_ROLES, layers="0,1")
    _, nulls_b = run_grid_stage(**_common(tiny), roles=GRID_ROLES, layers="0,1",
                                null_exclude_roles=GRID_NULL_EXCLUDE)
    pd.testing.assert_frame_equal(nulls_a, nulls_b)


# --- CLI: suffix, refuse-to-overwrite, separate checkpoints -----------------------

@pytest.fixture
def wired(monkeypatch, tiny):
    model, tok = tiny
    monkeypatch.setattr(runner, "_load_model", lambda key: (
        model, tok, {"chat_template_strategy": "chatml",
                     "num_layers": model.config.num_hidden_layers,
                     "hidden_dim": model.config.hidden_size}))
    return model, tok


@pytest.fixture
def dataset(tmp_path_factory):
    boards = [
        (["MOON"], ["SEA"], ["SHIP", "ENGINE", "TELESCOPE", "ANCHOR"]),
        (["SHIP", "ANCHOR"], ["MOON"], ["SEA"]),
        (["GLASS"], ["PLATE"], ["SCHOOL", "NIGHT", "STRING", "ROBIN", "MOON", "SEA"]),
        (["NIGHT"], ["MOON"], ["STRING", "SEA", "SHIP"]),
    ]
    hints = ["orbit", "harbour", "fragile", "dark"]
    rows = [{"output": h, "targets": str(t), "black": str(b), "tan": str(n)}
            for (t, b, n), h in zip(boards, hints)]
    path = tmp_path_factory.mktemp("data") / "clue_generation.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _args(argv):
    return build_parser().parse_args(argv)


def _patch(out, dataset, *extra):
    return ["causal-patch", "--model", "qwen", "--output-dir", str(out),
            "--dataset", dataset, "--condition", "no_social", "--pilot-n", "0",
            "--grid", "--layers", "0,1", "--window-widths", "1", "--batch-size", "4",
            *extra]


def _name(out, kind, suffix=""):
    tag = f"{suffix}_" if suffix else ""
    return out / f"qwen_causal_{kind}_counterfactual_{tag}no_social.parquet"


def test_patch_parser_exposes_the_new_flags():
    args = _args(["causal-patch", "--model", "qwen", "--output-dir", "/x",
                  "--dataset", "/d.csv", "--grid"])
    assert args.output_suffix == "" and not args.overwrite
    assert args.null_exclude_roles == "tested"
    a = _args(["causal-analyze", "--model", "qwen", "--output-dir", "/x", "--grid",
               "--merge-suffixes", "untested"])
    assert a.merge_suffixes == "untested" and a.output_suffix == ""


def test_suffixed_run_writes_beside_the_original_grid(wired, dataset, tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    assert runner.cmd_patch(_args(_patch(out, dataset, "--roles", "hint,final", "--resume"))) == 0
    original = pd.read_parquet(_name(out, "effects_grid"))
    assert runner.cmd_patch(_args(_patch(
        out, dataset, "--roles", "untested", "--null-exclude-roles", "grid",
        "--output-suffix", "untested", "--resume"))) == 0
    new = pd.read_parquet(_name(out, "effects_grid", "untested"))
    assert _name(out, "nulls", "untested").exists()
    assert set(new["role"]) == set(UNTESTED_ROLES)   # not resumed from the original checkpoint
    pd.testing.assert_frame_equal(original, pd.read_parquet(_name(out, "effects_grid")))


def test_unsuffixed_rerun_refuses_before_loading_the_model(dataset, tmp_path, monkeypatch):
    out = tmp_path / "o"
    out.mkdir()
    _name(out, "effects_grid").write_bytes(b"keep")

    def _no_model(_key):
        raise AssertionError("model loaded before the overwrite check")

    monkeypatch.setattr(runner, "_load_model", _no_model)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        runner.cmd_patch(_args(_patch(out, dataset, "--roles", "untested")))
    assert _name(out, "effects_grid").read_bytes() == b"keep"


def test_unsafe_grid_suffix_is_rejected(dataset, tmp_path):
    with pytest.raises(SystemExit, match="output-suffix"):
        runner.cmd_patch(_args(_patch(tmp_path, dataset, "--output-suffix", "a/b")))


def test_resume_into_a_checkpoint_of_other_roles_fails_loudly(wired, dataset, tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    runner.cmd_patch(_args(_patch(out, dataset, "--roles", "hint")))
    for p in out.glob("*.parquet"):
        p.unlink()
    with pytest.raises(ValueError, match="own --output-suffix"):
        runner.cmd_patch(_args(_patch(out, dataset, "--roles", "untested", "--resume")))


def test_analyze_merges_the_two_runs_by_turn_layer_role(wired, dataset, tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    runner.cmd_patch(_args(_patch(out, dataset, "--roles", "hint,final")))
    runner.cmd_patch(_args(_patch(out, dataset, "--roles", "untested",
                                  "--null-exclude-roles", "grid", "--output-suffix", "untested")))
    assert runner.cmd_analyze(_args([
        "causal-analyze", "--model", "qwen", "--output-dir", str(out),
        "--condition", "no_social", "--grid", "--merge-suffixes", "untested",
        "--n-boot", "20", "--n-perm", "10"])) == 0
    claims = pd.read_csv(out / "qwen_causal_grid_claims_counterfactual_base_untested_no_social.csv")
    assert set(claims["role"]) == {"hint", "final", *UNTESTED_ROLES}
    assert set(claims["layer"]) == {0, 1}
    # the suffixed run alone is analysable too
    assert runner.cmd_analyze(_args([
        "causal-analyze", "--model", "qwen", "--output-dir", str(out),
        "--condition", "no_social", "--grid", "--output-suffix", "untested",
        "--n-boot", "20", "--n-perm", "10"])) == 0
    assert (out / "qwen_causal_grid_claims_counterfactual_untested_no_social.csv").exists()


# --- merge semantics --------------------------------------------------------------

def _g(role, rows=(1, 2), effect=0.5, n=1):
    return pd.DataFrame([{"layer": 0, "role": role, "n_positions": n, "width": 1,
                          "row_id": r, "direction": "denoise", "effect": effect}
                         for r in rows])


def _n(rows=(1, 2), effect=0.0, matched=1, n=None):
    return pd.DataFrame([{"layer": 0, "role": "random_site",
                          "n_positions": matched if n is None else n, "matched_n": matched,
                          "matched_roles": "x", "width": 1, "row_id": r,
                          "direction": "denoise", "effect": effect} for r in rows])


def test_each_cell_is_compared_with_its_own_runs_null():
    grid, nulls = merge_grid_runs([("", _g("hint"), _n(effect=0.1)),
                                   ("untested", _g("list_end"), _n(effect=0.4))])
    table = analyze_grid(grid, nulls, n_boot=20, n_perm=10).set_index("role")
    assert table.loc["hint", "random_site_mean"] == pytest.approx(0.1)
    assert table.loc["list_end", "random_site_mean"] == pytest.approx(0.4)
    assert table.loc["hint", "n_paired"] == 2          # no double-counted turns


def test_merge_refuses_a_different_draw_overlapping_cells_or_directions():
    with pytest.raises(ValueError, match="same draw"):
        merge_grid_runs([("", _g("hint"), _n()), ("u", _g("question", rows=(1, 3)), _n())])
    with pytest.raises(ValueError, match="both grid runs"):
        merge_grid_runs([("", _g("hint"), _n()), ("u", _g("hint"), _n())])
    noise = _g("question").assign(direction="noise")
    with pytest.raises(ValueError, match="directions"):
        merge_grid_runs([("", _g("hint"), _n()), ("u", noise, _n())])


def test_underfilled_null_draws_are_not_paired():
    nulls = pd.concat([_n(rows=(1,), effect=0.2), _n(rows=(2,), effect=0.9, matched=1, n=0)])
    table = analyze_grid(_g("hint"), nulls, n_boot=20, n_perm=10)
    assert table.loc[0, "n_paired"] == 1
    assert table.loc[0, "random_site_mean"] == pytest.approx(0.2)


def test_paper_figure_loader_merges_suffixed_runs(tmp_path):
    from codenames.analysis.paper_figures import grid_curve, load_merged_grid

    _g("hint").to_parquet(tmp_path / "qwen_causal_effects_grid_counterfactual_no_social.parquet")
    _n(effect=0.1).to_parquet(tmp_path / "qwen_causal_nulls_counterfactual_no_social.parquet")
    _g("list_end").to_parquet(
        tmp_path / "qwen_causal_effects_grid_counterfactual_untested_no_social.parquet")
    _n(effect=0.7).to_parquet(
        tmp_path / "qwen_causal_nulls_counterfactual_untested_no_social.parquet")
    grid, nulls = load_merged_grid(str(tmp_path), "qwen", "no_social", "", "untested")
    assert set(grid["role"]) == {"hint", "list_end"}
    curve, band = grid_curve(grid, nulls, n_boot=10)
    assert set(curve["role"]) == {"hint", "list_end"}
    assert band["e"].iloc[0] == pytest.approx(0.1)     # the band stays the original run's
    with pytest.raises(SystemExit, match="missing"):
        load_merged_grid(str(tmp_path), "qwen", "no_social", "", "nope")


def test_width_zero_patches_through_the_last_block():
    from codenames.causal.grid import grid_band
    assert grid_band(5, 0, 33) == list(range(5, 32))
    assert grid_band(31, 0, 33) == [31]
    assert grid_band(32, 0, 33) == [32]
    assert grid_band(5, 3, 33) == [4, 5, 6]
