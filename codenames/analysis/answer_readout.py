"""The interventions read on the model's own answer, and the subspace split.

Reads the runs written by ``causal-steer --intervention equalise --arms
equalise,unrelated,overwrite,promote,promote_control --cumulative
--subspace-split``, whose rows carry the score of every candidate at the
output position. The quantities and the rules for reading them were fixed
before the runs (paper repo, ``prereg/2026-12-26_answer_readout_and_promotion.md``):

* ``a`` is the model's top candidate in the clean run and ``M`` its lead over
  the next candidate. ``margin_removed`` is ``100 * sum(M - M') / sum(M)``
  under an arm, ``flipped`` the share of turns whose top candidate is no
  longer ``a``. Turns whose ``a`` is not the recorded answer are left out
  and counted.
* ``top_is_promoted`` is the share of turns on which the promoted word is the
  top candidate, ``shift`` the mean change in ``score(w) - score(a)``.
* ``target_based`` is the paper's earlier quantity, the share of the
  target-minus-counterfactual logit difference removed, for validation.
* The split: the share of turns whose closest word is a target in the full
  state, inside the unembedding span, outside it, and outside a control span,
  and how much of the rise from the trough to the second peak survives.

    python -m codenames.analysis.answer_readout --models mistral,qwen,llama

Writes ``answer_readout_<cond>.csv`` and ``subspace_split_<cond>.csv`` (and
``subspace_rise_<cond>.csv``) to the analysis directory, and
``generation_check_<cond>.csv`` when the generation run on a subset of the
same turns is present.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .equalise_io import read_equalise

from .rotation_checks import CUM_STARTS, N_BOOT, boot_stats, giver_profiles

# (first peak, trough, second peak) of the similarity curve, per model.
PEAKS = {"mistral": (5, 13, 23), "qwen": (9, 16, 22), "llama": (5, 12, 22)}
ARMS = ("equalise", "unrelated", "overwrite", "promote", "promote_control")
HANDLINGS = ("all", "rule", "parsed")   # unparseable generated answers


def _lead(scores: np.ndarray, i: int) -> float:
    """Score of candidate ``i`` minus the best of the others."""
    return float(scores[i] - np.nanmax(np.delete(scores, i)))


def per_turn(cell: pd.DataFrame) -> pd.DataFrame:
    """One row per turn of one start layer; additive columns per arm.

    The three unrelated-word arms are averaged into ``unrelated``.
    """
    rows = {}
    for r in cell.itertuples():
        words = [str(w).lower() for w in r.cand_words]
        clean = np.asarray(r.cand_logits_clean, dtype=float)
        if len(words) < 2 or not np.isfinite(clean).all():
            continue
        a = int(np.argmax(clean))
        # A turn without a valid corrupted run adds nothing to either sum of
        # the target-based share; every other quantity keeps it.
        has_d = bool(np.isfinite(r.ld_corrupt))
        base = rows.setdefault(r.row_id, {
            "one": 1.0, "M": _lead(clean, a), "D": r.ld_clean - r.ld_corrupt if has_d else 0.0,
            "answer_recorded": words[a] == str(r.recorded_answer).lower(),
            "answer_is_target": words[a] in {str(t).lower() for t in r.targets}})
        scores = np.asarray(r.cand_logits, dtype=float)
        w = words.index(str(r.counterfactual_word).lower())
        arm = "unrelated" if r.arm.startswith("unrelated_") else r.arm
        values = {
            f"lost_{arm}": base["M"] - _lead(scores, a),
            f"flip_{arm}": float(int(np.argmax(scores)) != a),
            f"ld_lost_{arm}": r.ld_clean - r.ld_intervened if has_d else 0.0,
            f"topw_{arm}": float(int(np.argmax(scores)) == w),
            f"shift_{arm}": float((scores[w] - scores[a]) - (clean[w] - clean[a])),
        }
        base.setdefault("topw_clean", float(a == w))
        for key, value in values.items():
            base.setdefault(key, []).append(value)
    frame = pd.DataFrame.from_dict(rows, orient="index")
    for column in frame.columns:
        if frame[column].map(lambda v: isinstance(v, list)).any():
            frame[column] = frame[column].map(np.mean)      # the three unrelated words
    frame.index.name = "row_id"
    return frame


def _stats(columns) -> dict:
    present = [a for a in ARMS if f"lost_{a}" in columns]
    stats = {}
    for arm in present:
        stats[f"margin_removed:{arm}"] = (lambda c: lambda s: 100 * s[f"lost_{c}"] / s["M"])(arm)
        stats[f"flipped:{arm}"] = (lambda c: lambda s: 100 * s[f"flip_{c}"] / s["one"])(arm)
        stats[f"target_based:{arm}"] = (lambda c: lambda s: 100 * s[f"ld_lost_{c}"] / s["D"])(arm)
    if {"equalise", "unrelated"} <= set(present):
        stats["margin_removed:equalise-unrelated"] = (
            lambda s: 100 * (s["lost_equalise"] - s["lost_unrelated"]) / s["M"])
        stats["flipped:equalise-unrelated"] = (
            lambda s: 100 * (s["flip_equalise"] - s["flip_unrelated"]) / s["one"])
    if {"equalise", "overwrite"} <= set(present):
        stats["margin_removed:equalise/overwrite"] = (
            lambda s: s["lost_equalise"] / s["lost_overwrite"])
    if {"promote", "promote_control"} <= set(present):
        stats["top_is_promoted:clean"] = lambda s: 100 * s["topw_clean"] / s["one"]
        for arm in ("promote", "promote_control"):
            stats[f"top_is_promoted:{arm}"] = (
                lambda c: lambda s: 100 * s[f"topw_{c}"] / s["one"])(arm)
            stats[f"shift:{arm}"] = (lambda c: lambda s: s[f"shift_{c}"] / s["one"])(arm)
        stats["top_is_promoted:promote-control"] = (
            lambda s: 100 * (s["topw_promote"] - s["topw_promote_control"]) / s["one"])
        stats["shift:promote-control"] = (
            lambda s: (s["shift_promote"] - s["shift_promote_control"]) / s["one"])
    return stats


def cells(df: pd.DataFrame, layers, cluster: pd.Series, *, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Every quantity per start layer and subset, with turn and profile intervals."""
    out = []
    for layer in layers:
        turns = per_turn(df[(df["layer"] == layer) & (df["alpha"] == 1.0)])
        if turns.empty:
            continue
        kept = turns[turns["answer_recorded"]]
        subsets = {"all": kept, "answer_is_target": kept[kept["answer_is_target"]],
                   "answer_not_target": kept[~kept["answer_is_target"]]}
        for name, sub in subsets.items():
            numeric = sub.drop(columns=["answer_recorded", "answer_is_target"]).dropna()
            if numeric.empty:
                continue
            for q, (e, tl, th, pl, ph) in boot_stats(numeric, _stats(numeric.columns),
                                                     cluster=cluster, n_boot=n_boot).items():
                quantity, arm = q.split(":")
                out.append({"layer": int(layer), "subset": name, "quantity": quantity,
                            "arm": arm, "n": len(numeric), "n_turns_run": len(turns),
                            "share_top_is_recorded_answer": float(turns["answer_recorded"].mean()),
                            "estimate": e, "turn_lo": tl, "turn_hi": th,
                            "profile_lo": pl, "profile_hi": ph})
    return pd.DataFrame(out)


def manipulation_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Per start layer: did each arm do what it is defined to do?"""
    d = df[df["alpha"] == 1.0]
    rows = []
    for layer, cell in d.groupby("layer"):
        by = {arm: g.set_index("row_id") for arm, g in cell.groupby("arm")}
        row = {"layer": int(layer)}
        for arm, primary in [(a, "equalise") for a in by if a.startswith("unrelated_")] + \
                            [("promote_control", "promote")]:
            if arm in by and primary in by:
                ref = by[primary]["moved_total"].reindex(by[arm].index)
                row[f"max_rel_distance_gap:{arm}"] = float(
                    ((by[arm]["moved_total"] - ref).abs() / ref.clip(lower=1e-12)).max())
                row[f"max_abs_dcos_hint:{arm}"] = float(by[arm]["max_abs_dcos_hint"].max())
        if "promote" in by:
            p = by["promote"]
            row["promoted_is_closest"] = float(
                (p["cos_donor_after"] >= p["cos_max_before"] - 1e-9).mean())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------- subspace split

PARTS = ("full", "sub", "rest", "ctrl")


def split_curves(split: pd.DataFrame, targets: pd.Series) -> pd.DataFrame:
    """Share of turns whose closest word is a target, per layer and part."""
    hit = _hits(split, targets)
    return hit.groupby("layer")[[f"g_{p}" for p in PARTS] +
                                ["share_hint", "share_candidates", "share_hint_ctrl"]].mean()


def _hits(split: pd.DataFrame, targets: pd.Series) -> pd.DataFrame:
    sets = targets.map(lambda ts: {str(t).lower() for t in ts})
    out = split.copy()
    for part in PARTS:
        out[f"g_{part}"] = [str(w).lower() in sets[r] for w, r in
                            zip(out[f"closest_{part}"], out["row_id"])]
    return out


def rise_retained(split: pd.DataFrame, targets: pd.Series, *, low: int, high: int,
                  cluster: pd.Series, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Rise of each part's curve from ``low`` to ``high`` over the full state's."""
    hit = _hits(split, targets)
    wide = {}
    for part in PARTS:
        piv = hit.pivot(index="row_id", columns="layer", values=f"g_{part}").astype(float)
        wide[f"{part}_hi"], wide[f"{part}_lo"] = piv[high], piv[low]
    turns = pd.DataFrame(wide).dropna()
    turns["one"] = 1.0
    stats = {f"rise_{p}": (lambda c: lambda s: (s[f"{c}_hi"] - s[f"{c}_lo"]) / s["one"])(p)
             for p in PARTS}
    stats.update({f"rho_{p}": (lambda c: lambda s: (s[f"{c}_hi"] - s[f"{c}_lo"])
                               / (s["full_hi"] - s["full_lo"]))(p) for p in PARTS[1:]})
    res = boot_stats(turns, stats, cluster=cluster, n_boot=n_boot)
    return pd.DataFrame([{"quantity": q, "low": low, "high": high, "n": len(turns),
                          "estimate": e, "turn_lo": tl, "turn_hi": th,
                          "profile_lo": pl, "profile_hi": ph}
                         for q, (e, tl, th, pl, ph) in res.items()])


# ------------------------------------------------------------ generated answers

def pooled_generation_check(parts, score: pd.DataFrame, layers, cluster: pd.Series,
                            *, n_boot: int = N_BOOT) -> pd.DataFrame:
    """``generation_check`` over runs on disjoint turns of one sample. The
    no-op arm, run on some of the turns only, is read on those turns (its
    ``n`` says how many): the share of answers it changes is the noise floor
    of the readout."""
    gen = pd.concat(parts, ignore_index=True)
    clean = gen[gen["arm"] == "clean"]
    if clean["row_id"].duplicated().any():
        raise ValueError("generation runs overlap: a turn has more than one clean answer")
    out = [generation_check(gen[gen["arm"] != "noop"], score, layers, cluster, n_boot=n_boot)]
    noop_turns = set(gen.loc[gen["arm"] == "noop", "row_id"])
    if noop_turns:
        sub = gen[gen["row_id"].isin(noop_turns) & gen["arm"].isin(["clean", "noop"])]
        floor = generation_check(sub, score, layers, cluster, n_boot=n_boot)
        out.append(floor[floor["arm"] == "noop"])
    return pd.concat(out, ignore_index=True)


def _word(value) -> str:
    return "" if value is None or value != value else str(value).strip().lower()


def generation_check(gen: pd.DataFrame, score: pd.DataFrame, layers, cluster: pd.Series,
                     *, n_boot: int = N_BOOT) -> pd.DataFrame:
    """The arms read on the decoded answer, and its agreement with the scores.

    ``changed`` (G): share of turns whose generated answer differs from the
    clean generation, under three handlings of unparseable answers, all
    decided during analysis (prereg note of 2026-12-28): ``all`` keeps every
    turn and treats an unparseable answer as an answer of its own (the main
    handling); ``rule`` leaves out turns whose clean generation is
    unparseable and counts an unparseable answer under an arm as changed;
    ``parsed`` keeps only turns parsed in both runs. ``agrees`` (A): share of
    all turns whose generated answer is the top-scoring candidate of the
    score-based run under the same arm. ``is_promoted`` (P_gen): share of all
    turns whose generated answer is the promoted word.
    """
    clean_word = gen[gen["arm"] == "clean"].set_index("row_id")["generated_word"].map(_word)
    out = []
    for layer in layers:
        g = gen[(gen["layer"] == layer) & (gen["arm"] != "clean")]
        s = score[(score["layer"] == layer) & (score["alpha"] == 1.0)]
        s = s[s["row_id"].isin(clean_word.index)].set_index(["row_id", "arm"])
        rows = {}
        for r in g.itertuples():
            # The no-op arm has no score-based run: its scores are the clean ones.
            noop = r.arm == "noop"
            key = (r.row_id, "equalise" if noop else r.arm)
            if key not in s.index:
                continue
            ref = s.loc[key]
            words = [str(w).lower() for w in ref["cand_words"]]
            base_word = clean_word[r.row_id]
            base = rows.setdefault(r.row_id, {
                "one": 1.0, "parsed_clean": float(base_word != ""),
                "agree_clean": float(base_word == words[int(np.argmax(
                    np.asarray(ref["cand_logits_clean"], dtype=float)))]),
                "promoted_clean": float(base_word == str(ref["counterfactual_word"]).lower())})
            word = _word(r.generated_word)
            arm = "unrelated" if r.arm.startswith("unrelated_") else r.arm
            top = words[int(np.argmax(np.asarray(
                ref["cand_logits_clean" if noop else "cand_logits"], dtype=float)))]
            differs = float(word != base_word)
            both = base["parsed_clean"] * float(word != "")
            for key, value in {
                    f"chg_all_{arm}": differs, f"den_all_{arm}": 1.0,
                    f"chg_rule_{arm}": base["parsed_clean"] * differs,
                    f"den_rule_{arm}": base["parsed_clean"],
                    f"chg_parsed_{arm}": both * differs, f"den_parsed_{arm}": both,
                    f"unparsed_{arm}": float(word == ""),
                    f"agree_{arm}": float(word == top),
                    f"promoted_{arm}": float(word == str(ref["counterfactual_word"]).lower()),
            }.items():
                base.setdefault(key, []).append(value)
        frame = pd.DataFrame.from_dict(rows, orient="index")
        if frame.empty:
            continue
        for column in frame.columns:
            if frame[column].map(lambda v: isinstance(v, list)).any():
                frame[column] = frame[column].map(np.mean)
        frame.index.name = "row_id"
        arms = [a for a in ARMS + ("noop",) if f"agree_{a}" in frame.columns]
        stats = {"agrees:clean": lambda t: 100 * t["agree_clean"] / t["one"],
                 "unparsed:clean": lambda t: 100 * (t["one"] - t["parsed_clean"]) / t["one"],
                 "is_promoted:clean": lambda t: 100 * t["promoted_clean"] / t["one"]}
        share = lambda h, c: lambda t: 100 * t[f"chg_{h}_{c}"] / t[f"den_{h}_{c}"]
        for arm in arms:
            for h in HANDLINGS:
                stats[f"changed_{h}:{arm}"] = share(h, arm)
            stats[f"agrees:{arm}"] = (lambda c: lambda t: 100 * t[f"agree_{c}"] / t["one"])(arm)
            stats[f"unparsed:{arm}"] = (
                lambda c: lambda t: 100 * t[f"unparsed_{c}"] / t["one"])(arm)
        if {"equalise", "unrelated"} <= set(arms):
            for h in HANDLINGS:
                stats[f"changed_{h}:equalise-unrelated"] = (
                    lambda e, u: lambda t: e(t) - u(t))(share(h, "equalise"),
                                                         share(h, "unrelated"))
        if {"promote", "promote_control"} <= set(arms):
            for arm in ("promote", "promote_control"):
                stats[f"is_promoted:{arm}"] = (
                    lambda c: lambda t: 100 * t[f"promoted_{c}"] / t["one"])(arm)
            stats["is_promoted:promote-control"] = lambda t: 100 * (
                t["promoted_promote"] - t["promoted_promote_control"]) / t["one"]
        for q, (e, tl, th, pl, ph) in boot_stats(frame, stats, cluster=cluster,
                                                 n_boot=n_boot).items():
            quantity, arm = q.split(":")
            out.append({"layer": int(layer), "quantity": quantity, "arm": arm,
                        "n": len(frame), "n_parsed_clean": int(frame["parsed_clean"].sum()),
                        "estimate": e, "turn_lo": tl, "turn_hi": th,
                        "profile_lo": pl, "profile_hi": ph})
    return pd.DataFrame(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", default="mistral,qwen,llama")
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--analysis-dir", default="output/analysis")
    ap.add_argument("--corpus", default="output/clue_generation.csv")
    ap.add_argument("--condition", default="no_social")
    ap.add_argument("--suffix", default="answer_cum",
                    help="Run tag: <model>_causal_equalise_<suffix>_<condition>.parquet")
    ap.add_argument("--gen-suffix", default="answer_gen_cum,answer_gen_cum_ext",
                    help="Run tags of the generation runs, on disjoint turns of the same "
                         "sample; comma-separated, the files that exist are pooled.")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    cluster = giver_profiles(pd.read_csv(a.corpus))
    tables, checks, curves, rises, gens = [], [], [], [], []
    for m in a.models.split(","):
        path = os.path.join(a.output_dir, f"{m}_outputs",
                            f"{m}_causal_equalise_{a.suffix}_{a.condition}.parquet")
        if not os.path.exists(path):
            print(f"  {m}: no run at {path}")
            continue
        df = read_equalise(path, drop=False)
        tables.append(cells(df, CUM_STARTS[m], cluster, n_boot=a.n_boot).assign(model=m))
        checks.append(manipulation_checks(df).assign(model=m))
        gen_paths = [path.replace(f"_{a.suffix}_", f"_{tag}_") for tag in a.gen_suffix.split(",")]
        parts = [pd.read_parquet(q) for q in gen_paths if os.path.exists(q)]
        if parts:
            gens.append(pooled_generation_check(parts, df, CUM_STARTS[m], cluster,
                                                n_boot=a.n_boot).assign(model=m))
        split_path = path.replace(".parquet", "_split.parquet")
        if os.path.exists(split_path):
            split = pd.read_parquet(split_path)
            targets = df.drop_duplicates("row_id").set_index("row_id")["targets"]
            first, trough, second = PEAKS[m]
            curves.append(split_curves(split, targets).reset_index().assign(model=m))
            rises.append(pd.concat([
                rise_retained(split, targets, low=trough, high=second, cluster=cluster,
                              n_boot=a.n_boot).assign(peak="second"),
                rise_retained(split, targets, low=0, high=first, cluster=cluster,
                              n_boot=a.n_boot).assign(peak="first")]).assign(model=m))
    os.makedirs(a.analysis_dir, exist_ok=True)
    pd.set_option("display.width", 220)
    for name, parts in (("answer_readout", tables), ("answer_readout_checks", checks),
                        ("subspace_split", curves), ("subspace_rise", rises),
                        ("generation_check", gens)):
        if parts:
            frame = pd.concat(parts)
            frame.to_csv(os.path.join(a.analysis_dir, f"{name}_{a.condition}.csv"), index=False)
            print(f"\n== {name}\n{frame.round(3).to_string(index=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
