"""Token role map, the store, the ledger checks and the model table."""

import json

import numpy as np
import pytest
from transformers import AutoTokenizer

from codenames.app import bundle as B
from codenames.app import store
from codenames.app import transforms as T
from codenames.app import validate as V
from codenames.causal.basis import ROLES
from codenames.prompts import build_prompt

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TINY)


def _prompt(tok, hint, cands):
    return build_prompt(hint=hint, candidates=cands, giver_features={}, use_social_context=False,
                        tokenizer=tok, chat_template_strategy="chatml")[0]


def test_token_role_map_with_a_scaffolded_generation(tok):
    cands = ["moon", "sea", "ship", "star"]
    prompt = _prompt(tok, "ocean", cands)
    gen = 'The word that best matches the hint "ocean" is sea.'
    suffix, p_star = T.measurement(tok, prompt, gen, "sea")
    assert suffix == gen and p_star > 0
    m = T.token_role_map(tok, prompt, suffix, p_star, hint="ocean", candidates=cands,
                         clean_target="sea", donor_target="moon")
    n = len(tok(prompt + suffix)["input_ids"])
    assert len(m["text"]) == len(m["role"]) == n
    assert set(m["role"]) <= set(ROLES)
    assert m["p_star"] == p_star and m["p_read"] == p_star - 1 and m["p_read_resolved"]
    assert m["derived"]["p_read"] == [p_star - 1]
    assert m["derived"]["scaffold"] == list(range(m["n_prompt"], p_star - 1))
    # roles: the hint, both contrast words and the generation are located
    for role in ("hint", "cand_target", "cand_donor", "cand_other", "final", "generation"):
        assert role in m["role"], role
    assert m["role"][m["n_prompt"] - 1] == "final"
    assert "".join(m["text"][i] for i in range(*m["spans"]["hint"])).strip() == "ocean"
    assert "".join(m["text"][m["n_prompt"]:]) == suffix
    # cand_all is every candidate token, in order
    cand_tokens = [i for i, r in enumerate(m["role"]) if r.startswith("cand_")]
    assert m["derived"]["cand_all"] == cand_tokens


def test_token_role_map_without_pair_or_generation(tok):
    cands = ["moon", "sea", "ship"]
    prompt = _prompt(tok, "ocean", cands)
    suffix, p_star = T.measurement(tok, prompt, None, None)
    assert (suffix, p_star) == ("", -1)
    m = T.token_role_map(tok, prompt, suffix, p_star, hint="ocean", candidates=cands,
                         clean_target="sea", donor_target=None)
    assert "cand_donor" not in m["role"] and "generation" not in m["role"]
    assert m["p_read"] == len(m["text"]) - 1 and not m["p_read_resolved"]
    assert m["p_star"] is None


def test_model_table_matches_the_research_code():
    from codenames.analysis.equalise_summary import MODELS as EQ
    from codenames.cli import _LENS_CHAT_TEMPLATES, _LENS_TOKENIZERS

    for key, spec in B.MODELS.items():
        assert spec.hf_id == _LENS_TOKENIZERS[key]
        assert spec.strategy == _LENS_CHAT_TEMPLATES[key]
        assert spec.peaks == EQ[key]["peaks"]
        assert spec.n_layers == EQ[key]["last"]


def test_store_reads_a_bundle(tmp_path):
    (tmp_path / "aggregates").mkdir()
    (tmp_path / "boards" / "mistral").mkdir(parents=True)
    man = {"schema": 1, "models": {"mistral": {"label": "M", "showcase_row_ids": [7]}},
           "validation": {"n_fail": 0}}
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    (tmp_path / "board_index.json").write_text(json.dumps({"turns": [{"row_id": 7, "hint": "h"}]}))
    (tmp_path / "aggregates" / "mistral.json").write_text(json.dumps({"model": "mistral"}))
    (tmp_path / "boards" / "mistral" / "7.json").write_text(json.dumps({"row_id": 7}))
    store.set_root(tmp_path)
    try:
        assert store.models() == ["mistral"]
        assert store.model_info("mistral")["label"] == "M"
        assert store.aggregates("mistral") == {"model": "mistral"}
        assert store.turn(7)["hint"] == "h" and store.turn(8) is None
        assert store.showcase("mistral") == [7]
        assert store.board("mistral", 7) == {"row_id": 7}
        assert store.board("mistral", 8) is None
        assert store.validation() == {"n_fail": 0}
    finally:
        store._root = None
        store.clear_cache()


def test_checks_pass_fail_and_skip():
    agg = {"geometry": {"top1": [0.0] * 5 + [0.525] + [0.0] * 27}}
    res = {"mistral": {"aggregates": agg, "found": {}}}
    checks = V.run_checks(res)
    by = {(c["model"], c["check"]): c for c in checks}
    assert by[("mistral", "geometry cosine top-1 L5")]["status"] == "pass"
    assert by[("mistral", "geometry cosine top-1 L12")]["status"] == "FAIL"
    assert by[("mistral", "lens raw top-1 L22")]["status"] == "skipped"
    assert all(c["status"] == "skipped" for c in checks if c["model"] == "qwen")
    assert "expected" in V.format_checks(checks)
