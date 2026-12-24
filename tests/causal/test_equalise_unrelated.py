"""The unrelated-word control (review, 2026-12-24).

Each candidate is moved exactly as far as equalise moves it, toward (or away
from) a real unrelated clue word's state, with every hint cosine unchanged.
"""

import numpy as np
import torch
import pandas as pd
import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer

from codenames.causal.geometry import cosine_to, displacement_matched_rotation, equalise_cosines
from codenames.causal.stages import UNRELATED_ARMS, run_equalise_stage, unrelated_hints

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


@pytest.fixture(scope="module")
def tiny():
    model = AutoModelForCausalLM.from_pretrained(TINY)
    model.eval()
    return model, AutoTokenizer.from_pretrained(TINY)


def _frame():
    rows = [("water", ["sea"], ["moon"], ["ship"]), ("rocket", ["moon"], ["sea"], ["ship"]),
            ("harbour", ["ship"], ["sea"], ["moon"]), ("lantern", ["moon"], ["ship"], ["sea"]),
            ("violin", ["sea"], ["ship"], ["moon"]), ("seaweed", ["ship"], ["moon"], ["sea"])]
    return pd.DataFrame([{"row_id": i + 1, "output": h, "targets": t, "black": b, "tan": n,
                          "candidates": sorted(t + b + n)} for i, (h, t, b, n) in enumerate(rows)])


def _run(tiny, **kw):
    model, tok = tiny
    return run_equalise_stage(model=model, tokenizer=tok, df_sample=_frame(),
                              chat_template_strategy="chatml", mode="no_social", seed=2026,
                              arms=("equalise", "displacement") + UNRELATED_ARMS, **kw)


def test_unrelated_hints_exclude_the_board_and_the_pair():
    df = _frame()
    words = unrelated_hints(df, 1, exclude=("water", "rocket"), board=["moon", "sea", "ship"], k=3)
    assert len(words) == 3 and len(set(words)) == 3
    assert not {"water", "rocket", "seaweed"} & set(words)   # seaweed contains "sea"
    assert words == unrelated_hints(df, 1, exclude=("water", "rocket"),
                                    board=["moon", "sea", "ship"], k=3)   # seeded per turn


def test_direction_rotation_keeps_hint_cosines_and_distance_and_follows_the_sign():
    rng = np.random.default_rng(0)
    vecs = {w: rng.normal(size=16) for w in "abcd"}
    hint, word = rng.normal(size=16), rng.normal(size=16)
    primary = equalise_cosines(vecs, hint)
    signs = {w: (1.0 if w in "ab" else -1.0) for w in vecs}
    new = displacement_matched_rotation(vecs, hint, reference=primary, direction=word, signs=signs)
    before, after = cosine_to(vecs, hint), cosine_to(new, hint)
    for w in vecs:
        assert after[w] == pytest.approx(before[w], abs=1e-12)
        assert np.linalg.norm(new[w] - vecs[w]) == pytest.approx(
            np.linalg.norm(primary[w] - vecs[w]), rel=1e-9)
    # toward the word for +1, away for -1 (first order: distances are small here
    # only if the rotation is; check the sign of the change along the direction used)
    u = hint / np.linalg.norm(hint)
    for w in vecs:
        v = vecs[w]; vp = v - v.dot(u) * u
        r = word - word.dot(u) * u; r = r - r.dot(vp) / vp.dot(vp) * vp
        assert np.sign((new[w] - v).dot(r)) == signs[w]


@pytest.mark.parametrize("cumulative", [False, True])
def test_unrelated_arms_match_equalise_distances_and_leave_hint_cosines(tiny, cumulative):
    out = _run(tiny, layers=[0, 1], alphas=(1.0,), cumulative=cumulative)
    assert set(UNRELATED_ARMS) <= set(out["arm"])
    eq = out[out["arm"] == "equalise"].set_index(["row_id", "layer"])["moved_total"]
    for arm in UNRELATED_ARMS + ("displacement",):
        got = out[out["arm"] == arm].set_index(["row_id", "layer"])["moved_total"]
        np.testing.assert_allclose(got, eq.loc[got.index], rtol=1e-3 if not cumulative else 1e-2)
    ctl = out[out["arm"].isin(UNRELATED_ARMS + ("displacement",))]
    assert (ctl["max_abs_dcos_hint"] <= 1e-6).all()
    u = out[out["arm"].isin(UNRELATED_ARMS)]
    assert (u["unrelated_word"] != "").all() and u["cos_unrel_before"].notna().all()
    for r in u.itertuples():
        board = _frame().set_index("row_id").loc[r.row_id, "candidates"]
        assert not any(w in r.unrelated_word.lower() or r.unrelated_word.lower() in w for w in board)
    # equalise is unchanged by running the extra arms next to it
    plain = run_equalise_stage(model=tiny[0], tokenizer=tiny[1], df_sample=_frame(),
                               chat_template_strategy="chatml", mode="no_social", seed=2026,
                               layers=[0, 1], alphas=(1.0,), cumulative=cumulative)
    a = plain[plain["arm"] == "equalise"].set_index(["row_id", "layer"])["ld_intervened"]
    b = out[out["arm"] == "equalise"].set_index(["row_id", "layer"])["ld_intervened"]
    np.testing.assert_allclose(b, a.loc[b.index], atol=1e-4)


def test_max_turns_keeps_the_first_pairs(tiny):
    full = _run(tiny, layers=[1], alphas=(1.0,))
    two = _run(tiny, layers=[1], alphas=(1.0,), max_turns=2)
    assert list(dict.fromkeys(two["row_id"])) == list(dict.fromkeys(full["row_id"]))[:2]


@pytest.mark.parametrize("cumulative", [False, True])
def test_generation_readout(tiny, cumulative):
    out = _run(tiny, layers=[1], alphas=(0.0, 1.0), cumulative=cumulative, generate_tokens=6)
    clean = out[out["arm"] == "clean"]
    assert len(clean) == out["row_id"].nunique() and (clean["layer"] == -1).all()
    rest = out[out["arm"] != "clean"]
    assert rest["ld_intervened"].isna().all() and rest["generated_text"].notna().all()
    # alpha 0 moves nothing, so every arm reproduces the clean continuation
    a0 = rest[rest["alpha"] == 0.0].merge(clean[["row_id", "generated_text"]], on="row_id",
                                          suffixes=("", "_clean"))
    assert (a0["generated_text"] == a0["generated_text_clean"]).all()
    assert (rest[rest["alpha"] == 0.0]["same_as_clean"]).all()



@pytest.mark.parametrize("cumulative", [False, True])
def test_generation_hooks_act_on_the_prompt_pass(tiny, cumulative, monkeypatch):
    """In generation mode the arm must be written into the prompt pass (the
    tiny model's greedy text is too degenerate to show it, so the writes are
    counted): every non-clean continuation gets at least one full-prompt write,
    and decode steps are left alone."""
    import codenames.causal.stages as S
    writes = {"prompt": 0, "decode": 0}

    def counting(factory):
        def make(*a, **k):
            inner = factory(*a, **k)
            def hook(module, inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                before = hidden.clone()
                out = inner(module, inputs, output)
                after = out[0] if isinstance(out, tuple) else out
                if not torch.equal(before, after):
                    writes["prompt" if hidden.shape[1] > 1 else "decode"] += 1
                return out
            return hook
        return make

    monkeypatch.setattr(S, "_geometry_hook", counting(S._geometry_hook))
    monkeypatch.setattr(S, "_row_patch_hook", counting(S._row_patch_hook))
    out = _run(tiny, layers=[1], alphas=(1.0,), cumulative=cumulative, generate_tokens=4)
    assert writes["prompt"] >= 1 and writes["decode"] == 0
