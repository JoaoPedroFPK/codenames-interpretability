"""Does the closest word coincide with the word the model chooses? (exploratory)

For every layer we take the candidate whose mean-pooled state is closest in
cosine to the hint's (canonical alphabetical ordering, permutation 0) and
compare it with the model's own generated answer. All rates are over
*parseable* turns, i.e. turns whose generated word is one of the candidates;
the denominator of every quantity is written next to it in the output.

Quantities per model and layer (ratio of sums over turns; 95% intervals from
2,000 bootstrap draws resampling clue-giver profiles, seed 2026):

- ``target_top1``: the closest word is a target (parseable turns).
- ``agree``: the closest word is the model's answer (parseable turns).
- ``wrong_agree``: the same, on turns whose answer is not a target.
- ``wrong_uniform``: chance for a uniform pick from the board, 1/pool size,
  on those turns.
- ``wrong_position``: position-matched baseline on those turns: the
  probability, estimated from all other parseable turns with the same pool
  size at that layer, that the closest word sits at the list position of the
  model's answer (leave-one-turn-out).
- ``wrong_random_init``: on those turns, the closest word of a randomly
  initialised Qwen2.5-7B (weight seed 2027) is the model's answer; the
  random model's layer is matched by proportional depth.
- ``agree_independent``: the agreement expected if the model's answer and the
  closest word were independent given how often each is a target: each picks a
  target with its own overall rate (model accuracy; ``target_top1`` at that
  layer) and, within the targets or the non-targets of the board, a word
  uniformly, so E = a*c*mean(1/T) + (1-a)*(1-c)*mean(1/N) over turns.
- ``uniform``: 1 / pool size, over parseable turns.
- ``both_wrong_agree`` / ``both_wrong_chance``: turns whose answer is not a
  target *and* whose closest word is not a target; chance is 1 / number of
  non-target words on that board.

Model answers exist only for the canonical ordering, so the two random list
orderings cannot be scored against the model's own choice.

    python -m codenames.analysis.answer_agreement --models mistral,qwen,llama

Writes ``<analysis-dir>/answer_agreement_<cond>.csv`` (model x layer x
quantity: estimate, profile interval, denominator) and
``answer_agreement_summary_<cond>.csv`` (model accuracy on parseable turns).
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from codenames.analysis.rotation_checks import N_BOOT, boot_stats, giver_profiles

RANDOM_INIT = "random_qwen_s2027"


def closest_words(metrics_path: str) -> pd.DataFrame:
    """One row per (turn, layer): the closest candidate, its type and list position."""
    d = pd.read_parquet(metrics_path, columns=[
        "row_id", "layer", "word", "word_type", "permutation_id",
        "list_position", "cosine_to_hint_mean"])
    d = d[(d["permutation_id"] == 0) & (d["word_type"] != "hint")]
    top = d.loc[d.groupby(["row_id", "layer"])["cosine_to_hint_mean"].idxmax()]
    top = top[["row_id", "layer", "word", "word_type", "list_position"]].copy()
    top["word"] = top["word"].str.lower()
    return top, d


def board_info(cands: pd.DataFrame) -> pd.DataFrame:
    """Per turn: pool size, number of non-targets, targets, word -> list position."""
    b = cands.drop_duplicates(["row_id", "word"]).assign(w=lambda x: x["word"].str.lower())
    g = b.groupby("row_id")
    info = pd.DataFrame({
        "pool": g["w"].nunique(),
        "n_nontarget": g.apply(lambda x: int((x["word_type"] != "target").sum())),
        "n_target": g.apply(lambda x: int((x["word_type"] == "target").sum())),
        "targets": g.apply(lambda x: set(x.loc[x["word_type"] == "target", "w"])),
        "positions": g.apply(lambda x: dict(zip(x["w"], x["list_position"]))),
    })
    return info


def per_layer(model: str, output_dir: str, cond: str, cluster: pd.Series,
              n_boot: int) -> tuple:
    base = os.path.join(output_dir, f"{model}_outputs")
    top, cands = closest_words(os.path.join(base, f"{model}_metrics_{cond}.parquet"))
    info = board_info(cands)
    gen = pd.read_csv(os.path.join(base, f"{model}_generation_{cond}.csv"))
    gen = gen[gen["generated_in_candidates"].astype(bool)].set_index("row_id")
    answer = gen["generated_word"].str.lower()

    top = top[top["row_id"].isin(answer.index)].copy()
    top["answer"] = top["row_id"].map(answer)
    top["pool"] = top["row_id"].map(info["pool"])
    top["n_nontarget"] = top["row_id"].map(info["n_nontarget"])
    top["n_target"] = top["row_id"].map(info["n_target"])
    tg = top["row_id"].map(info["targets"])
    top["ans_target"] = [a in t for a, t in zip(top["answer"], tg)]
    top["top_target"] = top["word_type"].eq("target")
    top["agree"] = top["word"].eq(top["answer"])
    pos = top["row_id"].map(info["positions"])
    top["ans_pos"] = [p.get(a, np.nan) for p, a in zip(pos, top["answer"])]

    # Position-only baseline, leave-one-turn-out within (layer, pool size).
    cnt = top.groupby(["layer", "pool", "list_position"]).size()
    tot = top.groupby(["layer", "pool"]).size()
    key = pd.MultiIndex.from_arrays([top["layer"], top["pool"], top["ans_pos"]])
    c = cnt.reindex(key).fillna(0).to_numpy() - (top["list_position"].to_numpy() == top["ans_pos"].to_numpy())
    n = tot.reindex(pd.MultiIndex.from_arrays([top["layer"], top["pool"]])).to_numpy() - 1
    top["pos_base"] = np.where(n > 0, c / np.maximum(n, 1), np.nan)

    # Random-init closest word at the proportional depth.
    rpath = os.path.join(output_dir, f"{RANDOM_INIT}_outputs", f"{RANDOM_INIT}_metrics_{cond}.parquet")
    rtop, _ = closest_words(rpath)
    r_last, m_last = rtop["layer"].max(), top["layer"].max()
    top["r_layer"] = np.rint(top["layer"] * r_last / m_last).astype(int)
    rmap = rtop.set_index(["row_id", "layer"])["word"]
    top["r_agree"] = rmap.reindex(pd.MultiIndex.from_arrays([top["row_id"], top["r_layer"]])).to_numpy() == top["answer"].to_numpy()

    rows = []
    for layer, t in top.groupby("layer"):
        t = t.set_index("row_id")
        w = (~t["ans_target"]).astype(float)
        bw = w * (~t["top_target"]).astype(float)
        pt = pd.DataFrame({
            "one": 1.0,
            "ans_t": t["ans_target"].astype(float),
            "inv_t": 1.0 / t["n_target"],
            "inv_n": 1.0 / t["n_nontarget"],
            "inv_pool": 1.0 / t["pool"],
            "top_target": t["top_target"].astype(float),
            "agree": t["agree"].astype(float),
            "w": w,
            "w_agree": w * t["agree"],
            "w_uniform": w / t["pool"],
            "w_position": w * t["pos_base"].fillna(0),
            "w_rinit": w * t["r_agree"],
            "bw": bw,
            "bw_agree": bw * t["agree"],
            "bw_chance": bw / t["n_nontarget"],
        })
        stats = {
            "target_top1": (lambda s: s["top_target"] / s["one"], "parseable"),
            "agree_independent": (lambda s: (s["ans_t"] / s["one"]) * (s["top_target"] / s["one"]) * s["inv_t"] / s["one"]
                                  + (1 - s["ans_t"] / s["one"]) * (1 - s["top_target"] / s["one"]) * s["inv_n"] / s["one"],
                                  "parseable"),
            "uniform": (lambda s: s["inv_pool"] / s["one"], "parseable"),
            "agree": (lambda s: s["agree"] / s["one"], "parseable"),
            "wrong_agree": (lambda s: s["w_agree"] / s["w"], "answer not a target"),
            "wrong_uniform": (lambda s: s["w_uniform"] / s["w"], "answer not a target"),
            "wrong_position": (lambda s: s["w_position"] / s["w"], "answer not a target"),
            "wrong_random_init": (lambda s: s["w_rinit"] / s["w"], "answer not a target"),
            "both_wrong_agree": (lambda s: s["bw_agree"] / s["bw"], "answer and closest word not targets"),
            "both_wrong_chance": (lambda s: s["bw_chance"] / s["bw"], "answer and closest word not targets"),
        }
        res = boot_stats(pt, {k: f for k, (f, _) in stats.items()}, cluster=cluster, n_boot=n_boot)
        denom = {"parseable": len(pt), "answer not a target": int(w.sum()),
                 "answer and closest word not targets": int(bw.sum())}
        for q, (e, _tl, _th, pl, ph) in res.items():
            d = stats[q][1]
            rows.append({"model": model, "layer": int(layer), "quantity": q, "estimate": e,
                         "profile_lo": pl, "profile_hi": ph, "denominator": d, "n": denom[d],
                         "random_init_layer": int(t["r_layer"].iloc[0]) if q == "wrong_random_init" else np.nan})

    acc = gen.assign(t=lambda g: [a in info["targets"].get(r, set()) for r, a in zip(g.index, answer.reindex(g.index))])
    pt = pd.DataFrame({"one": 1.0, "correct": acc["t"].astype(float)})
    e, _a, _b, pl, ph = boot_stats(pt, {"acc": lambda s: s["correct"] / s["one"]},
                                   cluster=cluster, n_boot=n_boot)["acc"]
    summary = {"model": model, "accuracy_parseable": e, "profile_lo": pl, "profile_hi": ph,
               "n_parseable": len(pt), "n_turns": int(info.shape[0])}
    return pd.DataFrame(rows), summary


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
    tables, summaries = [], []
    for m in a.models.split(","):
        t, s = per_layer(m, a.output_dir, a.condition, cluster, a.n_boot)
        tables.append(t)
        summaries.append(s)
    os.makedirs(a.analysis_dir, exist_ok=True)
    out = pd.concat(tables)
    out.to_csv(os.path.join(a.analysis_dir, f"answer_agreement_{a.condition}.csv"), index=False)
    pd.DataFrame(summaries).to_csv(
        os.path.join(a.analysis_dir, f"answer_agreement_summary_{a.condition}.csv"), index=False)
    print(pd.DataFrame(summaries).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
