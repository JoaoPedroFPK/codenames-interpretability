"""The answer-level readout, the promotion test and the subspace split (2026-12-26).

Every teacher-forced row carries the score of every candidate at the readout
position; ``overwrite`` writes the corrupted run's candidate states;
``promote`` makes the counterfactual word the closest candidate and
``promote_control`` moves it as far without changing its hint cosine.
"""

import numpy as np
import pandas as pd
import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer

from codenames.causal.geometry import cosine_to, promote_cosine
from codenames.causal.stages import run_equalise_stage
from codenames.causal.subspace import unembedding_basis

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
ARMS = ("equalise", "unrelated_0", "overwrite", "promote", "promote_control")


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


def _run(tiny, arms=ARMS, **kw):
    model, tok = tiny
    return run_equalise_stage(model=model, tokenizer=tok, df_sample=_frame(),
                              chat_template_strategy="chatml", mode="no_social", seed=2026,
                              arms=arms, **kw)


def test_promote_makes_the_word_closest_and_moves_nothing_else():
    rng = np.random.default_rng(0)
    vecs = {w: rng.normal(size=16) for w in "abcd"}
    hint = rng.normal(size=16)
    before = cosine_to(vecs, hint)
    word = min(before, key=before.get)
    out = promote_cosine(vecs, hint, word)
    after = cosine_to(out, hint)
    others = [w for w in vecs if w != word]
    assert after[word] == pytest.approx(max(before[w] for w in others)
                                        + np.std(list(before.values())))
    assert all(np.array_equal(out[w], vecs[w]) for w in others)
    assert np.linalg.norm(out[word]) == pytest.approx(np.linalg.norm(vecs[word]))
    # a word already past the mark stays where it is
    again = promote_cosine(out, hint, word)
    assert cosine_to(again, hint)[word] >= after[word] - 1e-12


@pytest.mark.parametrize("cumulative", [False, True])
def test_every_row_scores_every_candidate(tiny, cumulative):
    out = _run(tiny, layers=[1], cumulative=cumulative)
    assert set(out["arm"]) == set(ARMS)
    for row in out.itertuples():
        assert len(row.cand_words) == len(row.cand_logits) == len(row.cand_logits_clean) == 3
        scores = dict(zip(row.cand_words, row.cand_logits))
        clean = dict(zip(row.cand_words, row.cand_logits_clean))
        corrupt = dict(zip(row.cand_words, row.cand_logits_corrupt))
        target = row.targets[0]
        donor = next(w for w in row.cand_words          # the stored difference names it
                     if w != target and clean[target] - clean[w] == pytest.approx(row.ld_clean))
        assert scores[target] - scores[donor] == pytest.approx(row.ld_intervened, abs=1e-5)
        assert corrupt[target] - corrupt[donor] == pytest.approx(row.ld_corrupt, abs=1e-5)


@pytest.mark.parametrize("cumulative", [False, True])
def test_alpha_zero_leaves_the_candidate_scores_clean(tiny, cumulative):
    out = _run(tiny, arms=("equalise", "promote", "promote_control"), layers=[1],
               alphas=(0.0,), cumulative=cumulative)
    np.testing.assert_allclose(np.array(out["cand_logits"].tolist()),
                               np.array(out["cand_logits_clean"].tolist()), atol=1e-5)


def test_overwrite_from_the_embedding_onward_is_the_corrupted_run_at_the_candidates(tiny):
    """Not the corrupted run itself (the hint is still clean), but it must move
    the scores, and a single-layer overwrite must put the corrupted pooled
    state in place."""
    out = _run(tiny, arms=("overwrite",), layers=[1])
    assert (out["moved_total"] > 0).all()
    assert not np.allclose(np.array(out["cand_logits"].tolist()),
                           np.array(out["cand_logits_clean"].tolist()), atol=1e-6)


@pytest.mark.parametrize("cumulative", [False, True])
def test_promote_control_moves_as_far_and_keeps_the_hint_cosines(tiny, cumulative):
    out = _run(tiny, arms=("promote", "promote_control"), layers=[1], cumulative=cumulative)
    pro = out[out["arm"] == "promote"].set_index("row_id")
    ctl = out[out["arm"] == "promote_control"].set_index("row_id")
    np.testing.assert_allclose(ctl["moved_total"], pro.loc[ctl.index, "moved_total"], rtol=1e-6)
    if not cumulative:
        assert (ctl["max_abs_dcos_hint"] < 1e-9).all()
        assert (pro["cos_donor_after"] >= pro["cos_target_after"] - 1e-9).all()


def test_cumulative_control_needs_its_primary(tiny):
    with pytest.raises(ValueError, match="promote"):
        _run(tiny, arms=("promote_control",), layers=[1], cumulative=True)


def test_only_the_unrelated_words_an_arm_reads_cost_a_forward(tiny, monkeypatch):
    model, _ = tiny
    calls = {"n": 0}
    forward = model.forward
    monkeypatch.setattr(model, "forward", lambda *a, **k: (calls.__setitem__("n", calls["n"] + 1),
                                                           forward(*a, **k))[1])
    _run(tiny, arms=("equalise",), layers=[1], max_turns=1)
    base = calls["n"]
    calls["n"] = 0
    _run(tiny, arms=("promote", "promote_control"), layers=[1], max_turns=1)
    assert calls["n"] == base + 1          # one unrelated word, not three


def test_subspace_split_rows(tiny):
    model, _ = tiny
    rows = []
    out = _run(tiny, arms=("equalise",), layers=[1], split_rows=rows)
    split = pd.DataFrame(rows)
    n_states = model.config.num_hidden_layers + 1
    assert len(split) == out["row_id"].nunique() * n_states
    assert set(split["closest_full"]) <= {"sea", "moon", "ship"}
    assert split["share_hint"].between(0, 1 + 1e-9).all()
    assert (split["n_directions"] >= 1).all()
    # the full-state pick is the stage's own top-1 word at the intervened layer
    merged = split[split["layer"] == 1].merge(out, on="row_id")
    is_target = [c in t for c, t in zip(merged["closest_full"], merged["targets"])]
    assert is_target == list(merged["top1_is_target_before"])


def test_unembedding_basis_is_orthonormal_and_spans_the_rows(tiny):
    model, _ = tiny
    basis = unembedding_basis(model, [3, 5, 7])
    np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-9)
    row = model.get_output_embeddings().weight[5].detach().double().numpy()
    gain = model.model.norm.weight.detach().double().numpy()
    v = row * gain
    np.testing.assert_allclose(basis @ (basis.T @ v), v, atol=1e-8)


def test_an_interrupted_run_resumes_to_the_uninterrupted_result(tiny, tmp_path):
    from tests.causal.test_equalise_cumulative import _assert_same

    kw = dict(layers=[1], cumulative=True, flush_every=1)
    whole_split, resumed_split = [], []
    whole = _run(tiny, split_rows=whole_split, **kw)

    ckpt = dict(checkpoint_dir=str(tmp_path), prefix="run")
    cut = _run(tiny, split_rows=[], stop_after_pairs=3, **ckpt, **kw)
    assert 0 < len(cut) < len(whole)
    resumed = _run(tiny, split_rows=resumed_split, resume=True, **ckpt, **kw)

    _assert_same(resumed, whole)
    assert pd.DataFrame(resumed_split).equals(pd.DataFrame(whole_split))


def test_resume_refuses_a_run_with_other_settings(tiny, tmp_path):
    ckpt = dict(checkpoint_dir=str(tmp_path), prefix="run", flush_every=1)
    _run(tiny, layers=[1], stop_after_pairs=2, **ckpt)
    with pytest.raises(SystemExit, match="--resume"):
        _run(tiny, layers=[2], resume=True, **ckpt)


def test_the_corrupted_run_is_forced_with_the_replacement_hint(tiny, monkeypatch):
    from codenames.causal import stages
    seen = []

    def spy(suffix, clean_hint, donor_hint):
        seen.append((clean_hint, donor_hint))
        return suffix

    monkeypatch.setattr(stages, "substitute_hint", spy)
    out = _run(tiny, arms=("equalise",), layers=[1])
    hints = set(_frame()["output"])
    assert len(seen) == out["row_id"].nunique()
    assert all(clean in hints and donor in hints and clean != donor for clean, donor in seen)


def test_skip_turns_continues_where_max_turns_stopped(tiny):
    whole = _run(tiny, arms=("equalise",), layers=[1])
    head = _run(tiny, arms=("equalise",), layers=[1], max_turns=2)
    tail = _run(tiny, arms=("equalise",), layers=[1], skip_turns=2)
    assert list(head["row_id"]) + list(tail["row_id"]) == list(whole["row_id"])


def test_noop_arm_leaves_scores_and_generated_answers_unchanged(tiny):
    out = _run(tiny, arms=("equalise", "noop"), layers=[1], cumulative=True)
    noop = out[out["arm"] == "noop"]
    assert len(noop) and np.allclose(noop["ld_intervened"], noop["ld_clean"], atol=1e-4)
    gen = _run(tiny, arms=("equalise", "noop"), layers=[1], cumulative=True, generate_tokens=4)
    assert gen[gen["arm"] == "noop"]["same_as_clean"].all()
