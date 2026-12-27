"""The answer-level analysis on hand-made rows with known answers."""

import numpy as np
import pandas as pd
import pytest

from codenames.analysis.answer_readout import (cells, manipulation_checks, per_turn,
                                                rise_retained, split_curves)

WORDS = ["moon", "sea", "ship"]


def _row(row_id, arm, scores, *, clean=(3.0, 1.0, 0.0), recorded="moon"):
    return {"row_id": row_id, "layer": 5, "arm": arm, "alpha": 1.0,
            "cand_words": WORDS, "cand_logits_clean": list(clean), "cand_logits": list(scores),
            "targets": ["moon"], "target": "moon", "counterfactual_word": "sea",
            "recorded_answer": recorded, "ld_clean": clean[0] - clean[1], "ld_corrupt": -2.0,
            "ld_intervened": scores[0] - scores[1], "moved_total": 1.0,
            "max_abs_dcos_hint": 0.0, "cos_donor_after": 0.9, "cos_max_before": 0.5}


def _frame():
    rows = []
    for rid in (1, 2):
        rows += [_row(rid, "equalise", (2.0, 1.0, 0.0)),            # margin 2 -> 1
                 _row(rid, "unrelated_0", (3.0, 1.0, 0.0)),         # unchanged
                 _row(rid, "unrelated_1", (3.0, 2.0, 0.0)),         # margin 2 -> 1
                 _row(rid, "overwrite", (0.0, 1.0, 0.0)),           # flipped, margin 2 -> -1
                 _row(rid, "promote", (1.0, 2.0, 0.0)),             # sea now on top
                 _row(rid, "promote_control", (3.0, 1.0, 0.0))]
    rows += [_row(3, arm, (3.0, 1.0, 0.0), recorded="ship") for arm in
             ("equalise", "unrelated_0", "unrelated_1", "overwrite", "promote", "promote_control")]
    return pd.DataFrame(rows)


def test_per_turn_margins_flips_and_the_unrelated_mean():
    t = per_turn(_frame())
    assert t.loc[1, "M"] == 2.0 and t.loc[1, "lost_equalise"] == 1.0
    assert t.loc[1, "lost_unrelated"] == pytest.approx(0.5)          # mean of 0 and 1
    assert t.loc[1, "lost_overwrite"] == 3.0 and t.loc[1, "flip_overwrite"] == 1.0
    assert t.loc[1, "topw_promote"] == 1.0 and t.loc[1, "topw_clean"] == 0.0
    assert t.loc[1, "shift_promote"] == pytest.approx(3.0)           # (2-1) - (1-3)
    assert not t.loc[3, "answer_recorded"]


def test_cells_use_only_turns_whose_top_candidate_is_the_recorded_answer():
    cluster = pd.Series([0, 1, 2, 3], index=[0, 1, 2, 3])
    out = cells(_frame(), [5], cluster, n_boot=50)
    q = out[out["subset"] == "all"].set_index(["quantity", "arm"])["estimate"]
    assert (out["n"] == 2).all() and (out["n_turns_run"] == 3).all()
    assert q["margin_removed", "equalise"] == pytest.approx(50.0)
    assert q["margin_removed", "equalise-unrelated"] == pytest.approx(25.0)
    assert q["flipped", "overwrite"] == pytest.approx(100.0)
    assert q["margin_removed", "equalise/overwrite"] == pytest.approx(1 / 3)
    assert q["top_is_promoted", "promote-control"] == pytest.approx(100.0)
    assert q["target_based", "equalise"] == pytest.approx(25.0)      # (2-1)/(2+2)


def test_manipulation_checks():
    c = manipulation_checks(_frame()).iloc[0]
    assert c["promoted_is_closest"] == 1.0
    assert c["max_rel_distance_gap:promote_control"] == 0.0


def test_split_curves_and_rise():
    targets = pd.Series({1: ["moon"], 2: ["moon"]})
    rows = []
    for rid in (1, 2):
        for layer, full, rest in ((0, "sea", "sea"), (1, "sea", "sea"), (2, "moon", "sea")):
            rows.append({"row_id": rid, "layer": layer, "closest_full": full,
                         "closest_sub": "moon", "closest_rest": rest, "closest_ctrl": full,
                         "share_hint": 0.1, "share_candidates": 0.2, "share_hint_ctrl": 0.01})
    split = pd.DataFrame(rows)
    g = split_curves(split, targets)
    assert list(g["g_full"]) == [0.0, 0.0, 1.0] and list(g["g_rest"]) == [0.0, 0.0, 0.0]
    rise = rise_retained(split, targets, low=1, high=2, cluster=pd.Series([0, 1], index=[1, 2]),
                         n_boot=20).set_index("quantity")["estimate"]
    assert rise["rho_rest"] == 0.0 and rise["rho_ctrl"] == 1.0
