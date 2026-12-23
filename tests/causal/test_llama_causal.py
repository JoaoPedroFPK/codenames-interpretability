"""The causal stages on Llama-3.1-8B-Instruct (CPU dry run of the T3d jobs).

Llama has geometry and lens results only. Before it gets GPU time these tests
run the equalise stage and the grid stage through the real Llama-3.1
tokenizer and the ``llama3`` prompt strategy, on a randomly initialised
three-block ``LlamaForCausalLM`` in bf16 (the dtype the loader uses). What
they guard: the chat template's tokens resolve to the right roles, a
word-first generation puts ``p_read`` on the generating position, every
equalise arm writes a finite row at every layer including the top state, and
the gate draw is disjoint from the confirmatory draw.

Skipped when the tokenizer is not in the local Hugging Face cache (it is a
gated repo; the weights are never needed here).
"""

import numpy as np
import pandas as pd
import pytest
import torch

from codenames.causal import runner
from codenames.causal.basis import ROLES, end_of_list_positions, role_of_each_token
from codenames.causal.grid import GRID_NULL_EXCLUDE, UNTESTED_ROLES, run_grid_stage
from codenames.causal.positions import answer_position, readout_index
from codenames.causal.stages import EQUALISE_ARMS, run_equalise_stage
from codenames.cli import build_parser
from codenames.prompts import build_prompt

LLAMA = "meta-llama/Llama-3.1-8B-Instruct"


@pytest.fixture(scope="module")
def llama_tok():
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(LLAMA, local_files_only=True)
    except Exception:  # not cached / no access
        pytest.skip("Llama-3.1 tokenizer not in the local HF cache")


@pytest.fixture(scope="module")
def tiny_llama(llama_tok):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(llama_tok), hidden_size=16, intermediate_size=32,
                      num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=4096,
                      bos_token_id=llama_tok.bos_token_id,
                      eos_token_id=llama_tok.eos_token_id)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    model.eval()
    return model, llama_tok


def _frame():
    return pd.DataFrame([
        {"row_id": 1, "output": "water", "targets": ["sea"], "black": ["moon"],
         "tan": ["ship"], "candidates": ["moon", "sea", "ship", "ice cream", "ice"]},
        {"row_id": 2, "output": "rocket", "targets": ["moon"], "black": ["sea"],
         "tan": ["ship"], "candidates": ["moon", "sea", "ship", "castle", "engine"]},
        {"row_id": 3, "output": "harbour", "targets": ["ship"], "black": ["sea"],
         "tan": ["moon"], "candidates": ["moon", "sea", "ship", "anchor"]},
    ])


def _word_first(path, df):
    """Llama's recorded generations are word-first: ``generated_text == word``."""
    rows = [{"row_id": r.row_id, "generated_text": r.targets[0],
             "generated_word": r.targets[0]} for r in df.itertuples()]
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _prompt(tok, hint="water", cands=("moon", "sea", "ship", "ice cream", "ice")):
    return build_prompt(hint=hint, candidates=list(cands), giver_features={},
                        use_social_context=False, tokenizer=tok,
                        chat_template_strategy="llama3")[0]


# --- prompt layout under the llama3 template --------------------------------------

def test_single_bos_and_roles_under_the_llama3_template(llama_tok):
    prompt = _prompt(llama_tok)
    ids = llama_tok(prompt)["input_ids"]
    assert ids.count(llama_tok.bos_token_id) == 1
    roles = role_of_each_token(llama_tok, prompt, hint="water",
                               candidates=["moon", "sea", "ship", "ice cream", "ice"],
                               clean_target="sea", donor_target="moon")
    named = [ROLES[r] for r in roles]
    assert named.count("hint") == 1 and named.count("cand_target") == 1
    assert named[-1] == "final" and llama_tok.decode([ids[-1]]) == "\n\n"
    cut = end_of_list_positions(llama_tok, prompt, hint="water",
                                candidates=["moon", "sea", "ship", "ice cream", "ice"])
    assert llama_tok.decode([ids[cut["list_end"][0]]]) == "\n"
    assert llama_tok.decode([ids[p] for p in cut["question_tail"]]) == \
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>"


def test_word_first_answer_reads_at_the_generating_position(llama_tok):
    for hint, word in [("water", "sea"), ("rocket", "moon"), ("cold", "ice cream")]:
        prompt = _prompt(llama_tok, hint=hint)
        n_prompt = len(llama_tok(prompt)["input_ids"])
        p_star = answer_position(llama_tok, prompt, word, word)
        assert p_star == n_prompt
        assert readout_index(p_star) == n_prompt - 1


# --- equalise stage ---------------------------------------------------------------

def test_equalise_runs_on_llama_in_bf16(tiny_llama, tmp_path):
    model, tok = tiny_llama
    df = _frame()
    out = run_equalise_stage(
        model=model, tokenizer=tok, df_sample=df, chat_template_strategy="llama3",
        mode="no_social", seed=2026, layers=[0, 1, 2, 3], alphas=(0.0, 1.0),
        generation_csv=_word_first(tmp_path / "g.csv", df))
    assert not out.empty
    assert set(out["arm"]) == set(EQUALISE_ARMS)
    assert set(out["layer"]) == {0, 1, 2, 3}
    num = out[["ld_clean", "ld_corrupt", "ld_intervened", "cos_target_after"]]
    assert np.isfinite(num.to_numpy(dtype=float)).all()
    # G1: alpha 0 is the identity
    zero = out[(out["alpha"] == 0) & (out["arm"] == "equalise")]
    np.testing.assert_allclose(zero["ld_intervened"], zero["ld_clean"], atol=0.05)
    # G2: the primary arm imposes the pool-mean cosine on the target
    one = out[(out["alpha"] == 1) & (out["arm"] == "equalise")]
    np.testing.assert_allclose(one["cos_target_after"], one["cos_pool_mean_before"], atol=1e-6)
    # the top state (after the final norm) is the readout itself: untouched
    top = out[out["layer"] == 3]
    np.testing.assert_allclose(top["ld_intervened"], top["ld_clean"], atol=0.05)


def test_untested_grid_runs_on_llama(tiny_llama, tmp_path):
    model, tok = tiny_llama
    df = _frame()
    grid, nulls = run_grid_stage(
        model=model, tokenizer=tok, df_sample=df, chat_template_strategy="llama3",
        mode="no_social", seed=2026, roles=UNTESTED_ROLES, layers="0,2",
        null_exclude_roles=GRID_NULL_EXCLUDE, batch_size=4,
        generation_csv=_word_first(tmp_path / "g.csv", df))
    assert set(grid["role"]) == set(UNTESTED_ROLES)
    assert grid.loc[grid["role"] == "question_tail", "n_positions"].eq(4).all()
    assert len(nulls)


# --- the CLI path a job takes, and the gate draw ----------------------------------

def _dataset(tmp_path, n=40):
    rng = np.random.default_rng(0)
    words = ["MOON", "SEA", "SHIP", "ENGINE", "ANCHOR", "NIGHT", "GLASS", "ROBIN",
             "STRING", "PLATE", "SCHOOL", "TELESCOPE"]
    rows = []
    for i in range(n):
        board = [str(w) for w in rng.choice(words, size=6, replace=False)]
        rows.append({"output": f"hint{i}", "targets": str(board[:1]),
                     "black": str(board[1:2]), "tan": str(board[2:])})
    path = tmp_path / "clue_generation.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def test_gate_draw_is_the_pilot_draw_and_disjoint_from_the_confirmatory_draw(tmp_path):
    path = _dataset(tmp_path, n=40)
    gate = runner._sample(path, 8, 2026, exclude_pilot_n=0)
    confirm = runner._sample(path, 20, 2026, exclude_pilot_n=8)
    assert len(gate) == 8 and len(confirm) == 20
    assert not set(gate["row_id"]) & set(confirm["row_id"])


def test_causal_steer_job_on_llama_writes_its_own_file(tiny_llama, tmp_path, monkeypatch):
    model, tok = tiny_llama
    monkeypatch.setattr(runner, "_load_model", lambda key: (
        model, tok, {"chat_template_strategy": "llama3", "num_layers": 3,
                     "hidden_dim": 16}))
    data = _dataset(tmp_path, n=12)
    from codenames.data import load_dataset
    full = load_dataset(data)
    gens = pd.DataFrame([{"row_id": r.row_id, "generated_text": r.targets[0].lower(),
                          "generated_word": r.targets[0].lower()} for r in full.itertuples()])
    gen_csv = tmp_path / "llama_generation_no_social.csv"
    gens.to_csv(gen_csv, index=False)
    out = tmp_path / "llama_outputs"
    argv = ["causal-steer", "--model", "llama", "--dataset", data, "--output-dir", str(out),
            "--intervention", "equalise", "--condition", "no_social", "--layers", "0,1,3",
            "--alphas", "0,1", "--sample-size", "6", "--pilot-n", "0",
            "--output-suffix", "gate", "--generation-csv", str(gen_csv)]
    assert runner.cmd_steer(build_parser().parse_args(argv)) == 0
    res = pd.read_parquet(out / "llama_causal_equalise_gate_no_social.parquet")
    assert set(res["arm"]) == set(EQUALISE_ARMS)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        runner.cmd_steer(build_parser().parse_args(argv))


def test_cumulative_equalise_and_persistence_on_llama_in_bf16(tiny_llama, tmp_path):
    model, tok = tiny_llama
    df = _frame()
    out = run_equalise_stage(
        model=model, tokenizer=tok, df_sample=df, chat_template_strategy="llama3",
        mode="no_social", seed=2026, layers=[0, 1], alphas=(1.0,), cumulative=True,
        generation_csv=_word_first(tmp_path / "g.csv", df))
    assert set(out["arm"]) == set(EQUALISE_ARMS)
    assert (out["layer_last"] == 2).all()
    cols = ["ld_intervened", "cos_target_p1", "cos_target_final", "cos_target_final_clean"]
    assert np.isfinite(out[cols].to_numpy(dtype=float)).all()
