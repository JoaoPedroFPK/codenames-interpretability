"""Checks on the rotation result that need no new runs.

Three questions about the equalise runs (``causal-steer --intervention
equalise``), all answered from the per-turn rows already saved:

1. **How large is the rotation at each layer?** Equalising moves every
   candidate to the board's mean hint-cosine, so its size depends on how
   spread the cosines are at that layer. Per layer (single-layer sweep,
   ``equalise`` rows) we report the target-minus-donor cosine gap removed,
   the RMS cosine change over the board (the clean cosine spread at that
   layer, read from the l-1 row's ``cos_spread_p1_clean``), the target's
   relative displacement ``2 sin(|dtheta|/2)`` (exact for a norm-preserving
   rotation) and the absolute distance moved per candidate.
2. **Effect per unit of cosine change.** The ratio-of-sums effect divided by
   the mean gap removed (and by the RMS change), bootstrapped jointly.
3. **Intervals clustered by clue-giver.** The corpus has no player id; the 21
   ``giver.*`` attributes define the profiles used in Appendix M. Every
   interval is given twice: resampling turns and resampling profiles, for
   equalise, the matched control, and their difference.

    python -m codenames.analysis.rotation_checks --models mistral,qwen,llama

Writes ``<analysis-dir>/rotation_size_<cond>.csv`` (per model x layer) and
``<analysis-dir>/rotation_cells_<cond>.csv`` (per model x run x layer x
quantity: estimate, turn CI, profile CI).
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, Sequence

import numpy as np
import pandas as pd

from .equalise_io import read_equalise

SEED = 2026
N_BOOT = 2000
# Peaks (first, second) and the trough layer reported in the paper, per model.
LAYERS = {"mistral": (5, 13, 23), "qwen": (9, 16, 21, 22), "llama": (5, 12, 22)}
CUM_STARTS = {"mistral": (5, 23), "qwen": (9, 22), "llama": (5, 22)}


def giver_profiles(corpus: pd.DataFrame) -> pd.Series:
    """Profile id per corpus row (= ``row_id``): the tuple of giver attributes."""
    cols = [c for c in corpus.columns if c.startswith("giver.")]
    key = corpus[cols].astype(str).agg("|".join, axis=1)
    return pd.Series(pd.factorize(key)[0], index=corpus.index, name="profile")


def _units(n_units: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_units, (n_boot, n_units))


def boot_stats(per_turn: pd.DataFrame, stats, *, cluster: pd.Series,
               n_boot: int = N_BOOT, seed: int = SEED) -> Dict[str, tuple]:
    """Estimate and two 95% intervals for each statistic.

    ``per_turn`` has one row per turn (index ``row_id``) and additive columns;
    every statistic in ``stats`` (name -> f(sums) on a Series of column sums)
    is a function of column SUMS, so a resample of clusters is the sum of the
    clusters' sums. Turns are resampled, then clue-giver profiles.
    """
    est = {k: f(per_turn.sum()) for k, f in stats.items()}
    out = {k: [v] for k, v in est.items()}
    for unit in ("turn", "profile"):
        groups = (per_turn if unit == "turn"
                  else per_turn.groupby(cluster.reindex(per_turn.index).to_numpy()).sum())
        arr = groups.to_numpy(dtype=float)
        idx = _units(len(arr), n_boot, seed)
        sums = arr[idx].sum(axis=1)                       # (n_boot, n_cols)
        frame = pd.DataFrame(sums, columns=per_turn.columns)
        for k, f in stats.items():
            vals = np.asarray(f(frame), dtype=float)
            out[k] += [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]
    return {k: tuple(v) for k, v in out.items()}


def metrics_spread(path: str, row_ids, layers) -> pd.DataFrame:
    """Clean hint-cosine spread (std over candidates, ddof 0) per (row, layer)
    from the geometry pipeline's per-candidate file; used where a sweep has no
    persistence columns (the first Mistral sweep). It matches the run-time pool
    mean to 1e-3 on 97% of Mistral turns."""
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["row_id", "layer", "word_type", "permutation_id",
                                     "use_social_context", "cosine_to_hint_mean"],
                      filters=[("row_id", "in", [int(r) for r in row_ids]),
                               ("layer", "in", [int(x) for x in layers]),
                               ("permutation_id", "=", 0),
                               ("use_social_context", "=", False)]).to_pandas()
    t = t[t["word_type"] != "hint"]
    return (t.groupby(["row_id", "layer"])["cosine_to_hint_mean"].std(ddof=0)
            .rename("rms_dcos").reset_index())


def rotation_size(sweep: pd.DataFrame, spread: pd.DataFrame = None) -> pd.DataFrame:
    """Per layer: how far equalising moves the board (single-layer sweep).

    ``spread`` (row_id, layer, rms_dcos) overrides the spread read from the
    sweep's own persistence columns."""
    eq = sweep[(sweep["arm"] == "equalise") & (sweep["alpha"] == 1.0)].copy()
    gap = eq["cos_target_before"] - eq["cos_donor_before"]
    gap_after = eq["cos_target_after"] - eq["cos_donor_after"]
    th0 = np.arccos(eq["cos_target_before"].clip(-1, 1))
    th1 = np.arccos(eq["cos_target_after"].clip(-1, 1))
    eq["gap_removed"] = gap - gap_after
    eq["abs_gap_removed"] = (gap - gap_after).abs()
    eq["target_dcos"] = (eq["cos_target_after"] - eq["cos_target_before"]).abs()
    eq["target_rel_dist"] = 2 * np.sin(np.abs(th1 - th0) / 2)
    eq["moved_per_cand"] = (eq["moved_total"] / eq["n_candidates"]
                            if "moved_total" in eq else np.nan)  # older sweeps lack it
    # Clean spread at layer l is the l-1 row's spread one layer downstream.
    if spread is None:
        spread = (eq[["row_id", "layer", "cos_spread_p1_clean"]]
                  .assign(layer=lambda d: d["layer"] + 1)
                  .rename(columns={"cos_spread_p1_clean": "rms_dcos"}))
    eq = eq.merge(spread, on=["row_id", "layer"], how="left")
    g = eq.groupby("layer")
    return pd.DataFrame({
        "n": g.size(),
        "gap_removed": g["gap_removed"].mean(),
        "abs_gap_removed": g["abs_gap_removed"].mean(),
        "target_dcos": g["target_dcos"].mean(),
        "rms_dcos": g["rms_dcos"].mean(),
        "target_rel_dist": g["target_rel_dist"].mean(),
        "moved_per_cand": g["moved_per_cand"].mean(),
        "gap_after_max": g.apply(lambda d: float((d["cos_target_after"]
                                                  - d["cos_donor_after"]).abs().max())),
    }).reset_index()


def _per_turn(cell: pd.DataFrame, arms: Sequence[str]) -> pd.DataFrame:
    """One row per turn: D, and the numerator per arm, plus the equalise gap."""
    piv = cell.pivot_table(index="row_id", columns="arm", values="ld_intervened")
    base = cell.drop_duplicates("row_id").set_index("row_id")
    out = pd.DataFrame({"D": base["ld_clean"] - base["ld_corrupt"]})
    for arm in arms:
        out[f"num_{arm}"] = base["ld_clean"] - piv[arm]
    # The unrelated-word control is the mean of its three words: with a
    # common D, the mean of their ratios of sums is the ratio of the mean
    # numerator, so it is carried as one column.
    unrel = [a for a in piv.columns if str(a).startswith("unrelated_")]
    if unrel:
        out["num_unrelated"] = (base["ld_clean"].to_numpy()[:, None]
                                - piv[unrel].reindex(base.index).to_numpy()).mean(axis=1)
    eq = cell[cell["arm"] == "equalise"].set_index("row_id")
    out["gap"] = (eq["cos_target_before"] - eq["cos_donor_before"]
                  - (eq["cos_target_after"] - eq["cos_donor_after"]))
    out["one"] = 1.0
    return out.dropna()


def cells(df: pd.DataFrame, layers, cluster: pd.Series, *, run: str,
          control: str = "displacement", n_boot: int = N_BOOT) -> pd.DataFrame:
    rows = []
    d = df[df["alpha"] == 1.0]
    for layer in layers:
        cell = d[d["layer"] == layer]
        if cell.empty:
            continue
        present = set(cell["arm"])
        arms = [a for a in ("equalise", "displacement") if a in present]
        if control == "unrelated" and not any(a.startswith("unrelated_") for a in present):
            continue
        pt = _per_turn(cell, arms)
        stats = {
            "equalise": lambda s: 100 * s["num_equalise"] / s["D"],
            "gap_removed": lambda s: s["gap"] / s["one"],
            "equalise_per_0.1cos": lambda s: 100 * s["num_equalise"] / s["D"] / (10 * s["gap"] / s["one"]),
        }
        for ctl in dict.fromkeys(["displacement", control]):
            if f"num_{ctl}" not in pt:
                continue
            stats[ctl] = (lambda c: lambda s: 100 * s[f"num_{c}"] / s["D"])(ctl)
            stats[f"equalise_minus_{ctl}"] = (
                lambda c: lambda s: 100 * (s["num_equalise"] - s[f"num_{c}"]) / s["D"])(ctl)
            # Rule 3 of the decision file, applied to the hint-specific part.
            stats[f"equalise_minus_{ctl}_per_0.1cos"] = (
                lambda c: lambda s: 100 * (s["num_equalise"] - s[f"num_{c}"]) / s["D"]
                / (10 * s["gap"] / s["one"]))(ctl)
            stats[f"ratio_{ctl}_to_equalise"] = (
                lambda c: lambda s: s[f"num_{c}"] / s["num_equalise"])(ctl)
        res = boot_stats(pt, stats, cluster=cluster, n_boot=n_boot)
        for q, (e, tl, th, pl, ph) in res.items():
            rows.append({"run": run, "layer": int(layer), "quantity": q, "n": len(pt),
                         "n_profiles": int(cluster.reindex(pt.index).nunique()),
                         "estimate": e, "turn_lo": tl, "turn_hi": th,
                         "profile_lo": pl, "profile_hi": ph,
                         "widening": (ph - pl) / (th - tl) if th > tl else np.nan})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", default="mistral,qwen,llama")
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--analysis-dir", default="output/analysis")
    ap.add_argument("--corpus", default="output/clue_generation.csv")
    ap.add_argument("--condition", default="no_social")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--chose-target", action="store_true",
                    help="Restrict every run to turns whose generated word is a target "
                         "(generated_correct in <model>_generation_<cond>.csv); outputs "
                         "get the suffix _chose_target.")
    a = ap.parse_args(argv)
    cluster = giver_profiles(pd.read_csv(a.corpus))
    sizes, all_cells = [], []
    for m in a.models.split(","):
        base = os.path.join(a.output_dir, f"{m}_outputs")
        keep = None
        if a.chose_target:
            gen = pd.read_csv(os.path.join(base, f"{m}_generation_{a.condition}.csv"))
            keep = set(gen.loc[gen["generated_correct"].astype(bool), "row_id"])

        def read(path, keep=keep):
            df = read_equalise(path)
            return df if keep is None else df[df["row_id"].isin(keep)]

        sweep = read(os.path.join(base, f"{m}_causal_equalise_sweep_{a.condition}.parquet"))
        spread = None
        if "cos_spread_p1_clean" not in sweep.columns:
            spread = metrics_spread(os.path.join(base, f"{m}_metrics_{a.condition}.parquet"),
                                    sweep["row_id"].unique(), sweep["layer"].unique())
        sizes.append(rotation_size(sweep, spread).assign(
            model=m, spread_source="metrics" if spread is not None else "run"))
        all_cells.append(cells(sweep, LAYERS[m], cluster, run="single",
                               n_boot=a.n_boot).assign(model=m))
        cum = os.path.join(base, f"{m}_causal_equalise_cum_matched_{a.condition}.parquet")
        if not os.path.exists(cum):
            cum = os.path.join(base, f"{m}_causal_equalise_cum_{a.condition}.parquet")
        if os.path.exists(cum):
            all_cells.append(cells(read(cum), CUM_STARTS[m], cluster,
                                   run="cumulative", n_boot=a.n_boot).assign(model=m))
        # Runs with the unrelated-word control, when present.
        for suffix, run, layers in (("unrelated", "unrelated", LAYERS[m]),
                                    ("unrelated_cum", "unrelated_cum", CUM_STARTS[m])):
            f = os.path.join(base, f"{m}_causal_equalise_{suffix}_{a.condition}.parquet")
            if os.path.exists(f):
                all_cells.append(cells(read(f), layers, cluster, run=run,
                                       control="unrelated", n_boot=a.n_boot).assign(model=m))
    os.makedirs(a.analysis_dir, exist_ok=True)
    size = pd.concat(sizes)
    cell = pd.concat(all_cells)
    tag = f"{a.condition}_chose_target" if a.chose_target else a.condition
    size.to_csv(os.path.join(a.analysis_dir, f"rotation_size_{tag}.csv"), index=False)
    cell.to_csv(os.path.join(a.analysis_dir, f"rotation_cells_{tag}.csv"), index=False)
    pd.set_option("display.width", 200)
    print(size[size.apply(lambda r: r["layer"] in LAYERS[r["model"]], axis=1)].round(4).to_string(index=False))
    print(cell.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
