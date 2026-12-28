"""Rotation restricted to turns where the closest word is the answer (exploratory).

The rotation is scored on the logit difference between the turn's scored
target (the first target the corpus lists) and the donor's target, so it only
measures the model's own preference on turns whose answer IS the scored target.
At each model's two peaks we split those turns by the closest word at that
layer (canonical ordering, mean pooling, from ``<model>_metrics_<cond>.parquet``):

- ``agree``: closest word = answer = scored target (main subset);
- ``other``: answer = scored target, closest word another board word
  (comparison group).

Turns whose closest word equals the answer but the answer is not the scored
target are only counted (``n_agree_not_scored``): the logit difference does
not score the model's answer there.

For each group, run (single layer; held from that layer through the last
block) and peak: equalise, the unrelated-word control, their difference, the
target-minus-donor cosine gap removed and both effects per 0.1 of that gap.
The two groups are bootstrapped jointly over clue-giver profiles (2,000 draws,
seed 2026), which also gives intervals for the between-group differences.
Equalising moves the closest word's cosine down to the board mean, so in
``agree`` it lowers the target's cosine more; the raw comparison is partly by
construction and the per-gap comparison is the fair one.

    python -m codenames.analysis.rotation_agreement --models mistral,qwen,llama

Writes ``<analysis-dir>/rotation_agreement_<cond>.csv``.
"""
from __future__ import annotations

import argparse
import ast
import os

import numpy as np
import pandas as pd

from .equalise_io import read_equalise

from codenames.analysis.answer_agreement import closest_words
from codenames.analysis.rotation_checks import CUM_STARTS, N_BOOT, _per_turn, boot_stats, giver_profiles

GROUPS = ("agree", "other")


def scored_target(corpus: pd.DataFrame) -> pd.Series:
    return corpus["targets"].map(lambda t: str(ast.literal_eval(t)[0]).lower())


def groups_at(model: str, output_dir: str, cond: str, layer: int, target: pd.Series) -> pd.DataFrame:
    base = os.path.join(output_dir, f"{model}_outputs")
    top, _ = closest_words(os.path.join(base, f"{model}_metrics_{cond}.parquet"))
    top = top[top["layer"] == layer].set_index("row_id")["word"]
    gen = pd.read_csv(os.path.join(base, f"{model}_generation_{cond}.csv")).set_index("row_id")
    gen = gen[gen["generated_in_candidates"].astype(bool)]
    ans = gen["generated_word"].str.lower()
    df = pd.DataFrame({"answer": ans, "closest": top.reindex(ans.index),
                       "target": target.reindex(ans.index)})
    df["scored"] = df["answer"] == df["target"]
    df["same"] = df["answer"] == df["closest"]
    df["group"] = np.select([df["scored"] & df["same"], df["scored"] & ~df["same"]],
                            ["agree", "other"], default="")
    df["agree_not_scored"] = df["same"] & ~df["scored"]
    return df


def run_cells(cell: pd.DataFrame, grp: pd.Series, cluster: pd.Series, n_boot: int):
    pt = _per_turn(cell, ["equalise"])
    pt = pt[pt.index.isin(grp.index[grp != ""])]
    g = grp.reindex(pt.index)
    cols = {}
    for name in GROUPS:
        m = (g == name).astype(float).to_numpy()[:, None]
        for c in ("D", "num_equalise", "num_unrelated", "gap", "one"):
            cols[f"{c}_{name}"] = pt[c].to_numpy() * m[:, 0]
    joint = pd.DataFrame(cols, index=pt.index)
    stats = {}
    for name in GROUPS:
        def mk(n):
            return {
                f"equalise_{n}": lambda s: 100 * s[f"num_equalise_{n}"] / s[f"D_{n}"],
                f"unrelated_{n}": lambda s: 100 * s[f"num_unrelated_{n}"] / s[f"D_{n}"],
                f"diff_{n}": lambda s: 100 * (s[f"num_equalise_{n}"] - s[f"num_unrelated_{n}"]) / s[f"D_{n}"],
                f"gap_{n}": lambda s: s[f"gap_{n}"] / s[f"one_{n}"],
                f"equalise_per_0.1gap_{n}": lambda s: 100 * s[f"num_equalise_{n}"] / s[f"D_{n}"]
                / (10 * s[f"gap_{n}"] / s[f"one_{n}"]),
                f"diff_per_0.1gap_{n}": lambda s: 100 * (s[f"num_equalise_{n}"] - s[f"num_unrelated_{n}"])
                / s[f"D_{n}"] / (10 * s[f"gap_{n}"] / s[f"one_{n}"]),
            }
        stats.update(mk(name))
    for q in ("equalise", "diff", "equalise_per_0.1gap", "diff_per_0.1gap"):
        stats[f"{q}_agree_minus_other"] = (
            lambda q: lambda s: stats[f"{q}_agree"](s) - stats[f"{q}_other"](s))(q)
    res = boot_stats(joint, stats, cluster=cluster, n_boot=n_boot)
    n = {name: int((g == name).sum()) for name in GROUPS}
    return res, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", default="mistral,qwen,llama")
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--analysis-dir", default="output/analysis")
    ap.add_argument("--corpus", default="output/clue_generation.csv")
    ap.add_argument("--condition", default="no_social")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    corpus = pd.read_csv(a.corpus)
    cluster, target = giver_profiles(corpus), scored_target(corpus)
    rows = []
    for m in a.models.split(","):
        base = os.path.join(a.output_dir, f"{m}_outputs")
        runs = {"single": read_equalise(os.path.join(base, f"{m}_causal_equalise_unrelated_{a.condition}.parquet")),
                "held": read_equalise(os.path.join(base, f"{m}_causal_equalise_unrelated_cum_{a.condition}.parquet"))}
        for k, layer in enumerate(CUM_STARTS[m]):
            grp_df = groups_at(m, a.output_dir, a.condition, layer, target)
            for run, df in runs.items():
                cell = df[(df["alpha"] == 1.0) & (df["layer"] == layer)]
                in_run = grp_df[grp_df.index.isin(cell["row_id"])]
                res, n = run_cells(cell, in_run["group"], cluster, a.n_boot)
                for q, (e, _tl, _th, pl, ph) in res.items():
                    rows.append({"model": m, "peak": k + 1, "layer": layer, "run": run, "quantity": q,
                                 "estimate": e, "profile_lo": pl, "profile_hi": ph,
                                 "n_agree": n["agree"], "n_other": n["other"],
                                 "n_agree_not_scored": int(in_run["agree_not_scored"].sum()),
                                 "n_run": int(cell["row_id"].nunique())})
    out = pd.DataFrame(rows)
    os.makedirs(a.analysis_dir, exist_ok=True)
    out.to_csv(os.path.join(a.analysis_dir, f"rotation_agreement_{a.condition}.csv"), index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
