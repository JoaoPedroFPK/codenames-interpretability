import pandas as pd

from codenames.analysis.answer_readout import generation_check


def _score(row_id, arm, logits, clean=(3.0, 1.0, 0.0)):
    return {"row_id": row_id, "layer": 5, "alpha": 1.0, "arm": arm,
            "cand_words": ["cat", "dog", "sun"], "cand_logits_clean": list(clean),
            "cand_logits": list(logits), "counterfactual_word": "dog"}


def _gen(row_id, arm, word, layer=5):
    return {"row_id": row_id, "layer": layer, "arm": arm, "generated_word": word}


def test_changed_agreement_and_promotion_shares():
    score = pd.DataFrame(
        [_score(r, a, (3.0, 1.0, 0.0)) for r in (1, 2, 3) for a in ("equalise", "promote_control")]
        + [_score(r, "promote", (1.0, 3.0, 0.0)) for r in (1, 2, 3)])
    gen = pd.DataFrame(
        [_gen(1, "clean", "cat", -1), _gen(2, "clean", "cat", -1), _gen(3, "clean", None, -1)]
        + [_gen(1, "equalise", "cat"), _gen(2, "equalise", None), _gen(3, "equalise", "cat")]
        + [_gen(r, "promote", "dog") for r in (1, 2, 3)]
        + [_gen(r, "promote_control", "cat") for r in (1, 2, 3)])
    cluster = pd.Series({1: "a", 2: "b", 3: "c"})
    out = generation_check(gen, score, [5], cluster, n_boot=20)
    value = out.set_index(["quantity", "arm"])["estimate"]

    assert out["n_parsed_clean"].iloc[0] == 2
    # Turn 3 has no clean answer and is left out; turn 2 is unparseable, so changed.
    assert value["changed_rule", "equalise"] == 50.0
    assert value["changed_rule", "promote"] == 100.0
    # Every turn, an unparseable answer being an answer of its own: turns 2 and 3 change.
    assert round(value["changed_all", "equalise"], 6) == round(200 / 3, 6)
    # Only turn 1 is parsed in both runs.
    assert value["changed_parsed", "equalise"] == 0.0
    assert round(value["unparsed", "equalise"], 6) == round(100 / 3, 6)
    assert round(value["agrees", "clean"], 6) == round(200 / 3, 6)
    assert value["agrees", "promote"] == 100.0
    assert value["is_promoted", "promote-control"] == 100.0


def test_pooled_runs_and_the_noise_floor_on_the_turns_that_have_it():
    import pytest
    from codenames.analysis.answer_readout import pooled_generation_check

    score = pd.DataFrame([_score(r, "equalise", (3.0, 1.0, 0.0)) for r in (1, 2, 3, 4)])
    first = pd.DataFrame([_gen(1, "clean", "cat", -1), _gen(2, "clean", "cat", -1),
                          _gen(1, "equalise", "dog"), _gen(2, "equalise", "cat")])
    ext = pd.DataFrame([_gen(3, "clean", "cat", -1), _gen(4, "clean", "cat", -1),
                        _gen(3, "equalise", "cat"), _gen(4, "equalise", "cat"),
                        _gen(3, "noop", "cat"), _gen(4, "noop", "sun")])
    cluster = pd.Series({1: "a", 2: "b", 3: "c", 4: "d"})
    out = pooled_generation_check([first, ext], score, [5], cluster, n_boot=20)
    row = out.set_index(["quantity", "arm"])

    assert row.loc[("changed_all", "equalise"), "estimate"] == 25.0      # one of four turns
    assert row.loc[("changed_all", "equalise"), "n"] == 4
    assert row.loc[("changed_all", "noop"), "estimate"] == 50.0          # one of the two it ran on
    assert row.loc[("changed_all", "noop"), "n"] == 2
    assert row.loc[("agrees", "noop"), "estimate"] == 50.0               # scored against the clean top
    with pytest.raises(ValueError):
        pooled_generation_check([first, first], score, [5], cluster, n_boot=20)
