"""Two exploratory looks at the second similarity peak, on stored data.

Neither has a decision rule; both were chosen after the answer-level runs
were read (paper repo, prereg addendum of 2026-12-28) and are reported as
exploratory.

(a) Does the second peak follow the answer? On turns where the closest word
    at the first peak is not the model's generated answer, how often is the
    closest word at the second peak the answer, and the reverse. The
    reference is what the target rate alone predicts: a closest word that is
    a target as often as observed but indifferent to which word of that kind
    the model answers.

(b) Which side moves between the trough and the second peak? Candidates of
    one layer are ranked against the hint state of the other. Ranks within a
    turn only, on the stored 100-turn subsample of pooled states.

    python -m codenames.analysis.second_peak_exploratory --models mistral,qwen,llama

Writes ``second_peak_follows_answer_<cond>.csv`` and
``second_peak_hybrid_<cond>.csv`` to the analysis directory.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .answer_readout import PEAKS
from .rotation_checks import N_BOOT, boot_stats, giver_profiles


def closest_words(metrics_path: str, layers) -> pd.DataFrame:
    """Per turn and layer: the closest word, the targets, the board size."""
    t = pq.read_table(metrics_path, columns=["row_id", "layer", "word", "word_type",
                                             "permutation_id", "use_social_context",
                                             "cosine_to_hint_mean"],
                      filters=[("layer", "in", [int(x) for x in layers]),
                               ("permutation_id", "=", 0),
                               ("use_social_context", "=", False)]).to_pandas()
    t = t[t["word_type"] != "hint"].dropna(subset=["cosine_to_hint_mean"])
    t["word"] = t["word"].astype(str).str.lower()
    top = t.loc[t.groupby(["row_id", "layer"])["cosine_to_hint_mean"].idxmax()]
    closest = top.pivot(index="row_id", columns="layer", values="word")
    board = t[t["layer"] == layers[0]].groupby("row_id")
    closest["targets"] = board.apply(
        lambda g: frozenset(g.loc[g["word_type"] == "target", "word"]), include_groups=False)
    closest["n_board"] = board.size()
    return closest


def follows_answer(closest: pd.DataFrame, answers: pd.Series, *, first: int, second: int,
                   cluster: pd.Series, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Observed and target-rate-predicted agreement of one peak, given the other misses."""
    d = closest.join(answers.rename("answer"), how="inner").dropna()
    answer_is_target = np.array([a in ts for a, ts in zip(d["answer"], d["targets"])])
    n_targets = d["targets"].map(len).to_numpy()
    n_other = d["n_board"].to_numpy() - n_targets
    cols = {"one": np.ones(len(d))}
    for name, layer in (("first", first), ("second", second)):
        hit = (d[layer] == d["answer"]).to_numpy(dtype=float)
        is_target = np.array([w in ts for w, ts in zip(d[layer], d["targets"])])
        # Same kind as the answer, picked without regard to which one it is.
        predicted = np.where(is_target & answer_is_target, 1.0 / np.maximum(n_targets, 1),
                             np.where(~is_target & ~answer_is_target,
                                      1.0 / np.maximum(n_other, 1), 0.0))
        cols[f"hit_{name}"], cols[f"pred_{name}"] = hit, predicted
    for name, other in (("second", "first"), ("first", "second")):
        miss = 1.0 - cols[f"hit_{other}"]
        cols[f"miss_{other}"] = miss
        cols[f"hit_{name}_given_miss"] = cols[f"hit_{name}"] * miss
        cols[f"pred_{name}_given_miss"] = cols[f"pred_{name}"] * miss
        cols[f"hit_{name}_given_hit"] = cols[f"hit_{name}"] * cols[f"hit_{other}"]
    turns = pd.DataFrame(cols, index=d.index)
    stats = {}
    for name, other in (("second", "first"), ("first", "second")):
        stats[f"{name}=answer"] = (lambda c: lambda s: 100 * s[f"hit_{c}"] / s["one"])(name)
        stats[f"{name}=answer | {other} misses"] = (
            lambda c, o: lambda s: 100 * s[f"hit_{c}_given_miss"] / s[f"miss_{o}"])(name, other)
        stats[f"predicted {name}=answer | {other} misses"] = (
            lambda c, o: lambda s: 100 * s[f"pred_{c}_given_miss"] / s[f"miss_{o}"])(name, other)
        stats[f"observed-predicted, {name} | {other} misses"] = (
            lambda c, o: lambda s: 100 * (s[f"hit_{c}_given_miss"] - s[f"pred_{c}_given_miss"])
            / s[f"miss_{o}"])(name, other)
        stats[f"{name}=answer | {other} hits"] = (
            lambda c, o: lambda s: 100 * s[f"hit_{c}_given_hit"]
            / (s["one"] - s[f"miss_{o}"]))(name, other)
    res = boot_stats(turns, stats, cluster=cluster, n_boot=n_boot)
    return pd.DataFrame([{"quantity": q, "n": len(turns),
                          "n_first_misses": int(turns["miss_first"].sum()),
                          "n_second_misses": int(turns["miss_second"].sum()),
                          "estimate": e, "turn_lo": tl, "turn_hi": th,
                          "profile_lo": pl, "profile_hi": ph}
                         for q, (e, tl, th, pl, ph) in res.items()])


def hybrid_ranks(index: pd.DataFrame, vectors: np.ndarray, *, trough: int, second: int,
                 cluster: pd.Series, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Closest-is-target share with the hint and candidates taken from either layer."""
    ix = index[(index["pooling_method"] == "mean") & index["vector_valid"]
               & index["layer"].isin([trough, second])]
    rows = {}
    for row_id, turn in ix.groupby("row_id"):
        states = {}
        for layer, g in turn.groupby("layer"):
            hint = g[g["word_type"] == "hint"]
            cands = g[g["word_type"] != "hint"]
            if hint.empty or cands.empty:
                break
            unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
            states[layer] = (unit(vectors[hint["record_idx"].iloc[0]].astype(np.float64)),
                             unit(vectors[cands["record_idx"].to_numpy()].astype(np.float64)),
                             (cands["word_type"] == "target").to_numpy())
        if len(states) < 2:
            continue
        row = {"one": 1.0}
        for cand_layer, hint_layer, name in ((trough, trough, "trough"),
                                             (second, second, "second"),
                                             (second, trough, "cand_second_hint_trough"),
                                             (trough, second, "cand_trough_hint_second")):
            cos = states[cand_layer][1] @ states[hint_layer][0]
            is_target = states[cand_layer][2]
            order = np.argsort(-cos)
            row[f"g_{name}"] = float(is_target[order[0]])
            row[f"rr_{name}"] = 1.0 / (1 + int(np.argmax(is_target[order])))
        rows[row_id] = row
    turns = pd.DataFrame.from_dict(rows, orient="index")
    names = ("trough", "second", "cand_second_hint_trough", "cand_trough_hint_second")
    stats = {}
    for name in names:
        stats[f"closest_is_target:{name}"] = (lambda c: lambda s: s[f"g_{c}"] / s["one"])(name)
        stats[f"reciprocal_rank_best_target:{name}"] = (
            lambda c: lambda s: s[f"rr_{c}"] / s["one"])(name)
    for name in names[2:]:
        stats[f"share_of_rise:{name}"] = (lambda c: lambda s: (s[f"g_{c}"] - s["g_trough"])
                                          / (s["g_second"] - s["g_trough"]))(name)
        stats[f"share_of_rr_rise:{name}"] = (lambda c: lambda s: (s[f"rr_{c}"] - s["rr_trough"])
                                             / (s["rr_second"] - s["rr_trough"]))(name)
    res = boot_stats(turns, stats, cluster=cluster, n_boot=n_boot)
    return pd.DataFrame([{"quantity": q.split(":")[0], "states": q.split(":")[1],
                          "n": len(turns), "estimate": e, "turn_lo": tl, "turn_hi": th,
                          "profile_lo": pl, "profile_hi": ph}
                         for q, (e, tl, th, pl, ph) in res.items()])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", default="mistral,qwen,llama")
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--analysis-dir", default="output/analysis")
    ap.add_argument("--corpus", default="output/clue_generation.csv")
    ap.add_argument("--condition", default="no_social")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    cluster = giver_profiles(pd.read_csv(a.corpus))
    follows, hybrids = [], []
    for m in a.models.split(","):
        base = os.path.join(a.output_dir, f"{m}_outputs")
        first, trough, second = PEAKS[m]
        gen = pd.read_csv(os.path.join(base, f"{m}_generation_{a.condition}.csv"))
        gen = gen[gen["generated_in_candidates"].astype(bool)]
        answers = gen.set_index("row_id")["generated_word"].astype(str).str.lower()
        closest = closest_words(os.path.join(base, f"{m}_metrics_{a.condition}.parquet"),
                                [first, second])
        follows.append(follows_answer(closest, answers, first=first, second=second,
                                      cluster=cluster, n_boot=a.n_boot).assign(model=m))
        index_path = os.path.join(base, f"{m}_vectors_subsample_index_{a.condition}.csv")
        if os.path.exists(index_path):
            vectors = np.load(os.path.join(
                base, f"{m}_vectors_subsample_{a.condition}_f16.npz"))["vectors"]
            hybrids.append(hybrid_ranks(pd.read_csv(index_path), vectors, trough=trough,
                                        second=second, cluster=cluster,
                                        n_boot=a.n_boot).assign(model=m))
    os.makedirs(a.analysis_dir, exist_ok=True)
    pd.set_option("display.width", 220)
    for name, parts in (("second_peak_follows_answer", follows),
                        ("second_peak_hybrid", hybrids)):
        if parts:
            frame = pd.concat(parts)
            frame.to_csv(os.path.join(a.analysis_dir, f"{name}_{a.condition}.csv"), index=False)
            print(f"\n== {name}\n{frame.round(3).to_string(index=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
