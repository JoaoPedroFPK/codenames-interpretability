"""Summarise the geometric-intervention (equalise) runs: effects, CIs, ratios.

Reads the per-turn parquet files written by ``causal-steer --intervention
equalise`` and reports, per (layer, arm, alpha):

    e = sum(LD_clean - LD_intervened) / sum(LD_clean - LD_corrupt)

(share of the answer's logit difference destroyed; ratio of sums), with a
95% percentile bootstrap over turns, plus the flip rate (LD_intervened < 0)
and the mean |LD_clean - LD_intervened| in logits. Ratios between cells
(swap / equalise, L23 / peak, L5 / L23) are bootstrapped jointly, by
resampling the same turns for both cells.

    python -m codenames.analysis.equalise_summary                 # Mistral, every file present
    python -m codenames.analysis.equalise_summary --strict        # fail if the sweep is missing
    python -m codenames.analysis.equalise_summary --model qwen    # Qwen (peaks 9, 22)

Inputs (under ``--output-dir``, default ``output``), for ``<m>`` = ``--model``:
    <m>_outputs/<m>_causal_equalise_sweep_<cond>.parquet           all layers, alpha = 1
    <m>_outputs/<m>_causal_equalise[_dose]_<cond>.parquet          dose run at the two peaks
    random_qwen_outputs/random_qwen_causal_equalise_<cond>.parquet random-init null (Mistral only)
    <m>_outputs/<m>_causal_equalise[_gate]_with_social.parquet     gate run (G1, G4)

Writes ``analysis/equalise_cells[_<m>]_<cond>.csv`` (one row per cell and file)
and ``analysis/equalise_key_numbers[_<m>]_<cond>.csv`` (the values the paper
quotes); the suffix is omitted for Mistral, whose file names predate the flag.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .equalise_io import read_equalise

SEED = 2026
N_BOOT = 10_000

# Per model: the two similarity peaks (top-1 maxima of the cosine readout),
# the band searched for the second-peak maximum, and the last layer index of
# the residual stream (the post-final-norm entry). Mistral's band is the one
# its August numbers were reported on; the others start halfway between peaks.
MODELS = {
    "mistral": {"peaks": (5, 23), "band2": (17, 29), "last": 32},
    "qwen": {"peaks": (9, 22), "band2": (16, 27), "last": 28},
    "llama": {"peaks": (5, 22), "band2": (14, 31), "last": 32},
}


def _pivot(df: pd.DataFrame, layer: int, arm: str, alpha: float) -> pd.DataFrame:
    c = df[(df["layer"] == layer) & (df["arm"] == arm) & np.isclose(df["alpha"], alpha)]
    return c.set_index("row_id")[["ld_clean", "ld_corrupt", "ld_intervened"]].sort_index()


def _boot_idx(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _ratio_of_sums(num: np.ndarray, den: np.ndarray, idx: Optional[np.ndarray] = None):
    if idx is None:
        return float(num.sum() / den.sum())
    return num[idx].sum(axis=1) / den[idx].sum(axis=1)


def cell_effect(c: pd.DataFrame, *, n_boot: int = N_BOOT, seed: int = SEED) -> Dict[str, float]:
    num = (c["ld_clean"] - c["ld_intervened"]).to_numpy()
    den = (c["ld_clean"] - c["ld_corrupt"]).to_numpy()
    idx = _boot_idx(len(c), n_boot, seed)
    bs = _ratio_of_sums(num, den, idx)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"n": int(len(c)), "e": _ratio_of_sums(num, den), "lo": float(lo), "hi": float(hi),
            "flip_rate": float((c["ld_intervened"] < 0).mean()),
            "flip_rate_clean_correct": float((c.loc[c["ld_clean"] > 0, "ld_intervened"] < 0).mean()),
            "moved_gt1_logit": float((np.abs(num) > 1).mean()),
            "mean_abs_dld": float(np.abs(num).mean()),
            "ld_clean_mean": float(c["ld_clean"].mean()),
            "ld_corrupt_mean": float(c["ld_corrupt"].mean())}


def joint_ratio(a: pd.DataFrame, b: pd.DataFrame, *, n_boot: int = N_BOOT,
                seed: int = SEED) -> Tuple[float, float, float]:
    """e(a) / e(b) with the same turns resampled for both cells."""
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    na = (a["ld_clean"] - a["ld_intervened"]).to_numpy(); da = (a["ld_clean"] - a["ld_corrupt"]).to_numpy()
    nb = (b["ld_clean"] - b["ld_intervened"]).to_numpy(); db = (b["ld_clean"] - b["ld_corrupt"]).to_numpy()
    idx = _boot_idx(len(common), n_boot, seed)
    bs = _ratio_of_sums(na, da, idx) / _ratio_of_sums(nb, db, idx)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return _ratio_of_sums(na, da) / _ratio_of_sums(nb, db), float(lo), float(hi)


def all_cells(df: pd.DataFrame, source: str, **kw) -> pd.DataFrame:
    rows = []
    for (layer, arm, alpha), _ in df.groupby(["layer", "arm", "alpha"]):
        r = cell_effect(_pivot(df, layer, arm, alpha), **kw)
        rows.append({"source": source, "layer": int(layer), "arm": arm, "alpha": float(alpha), **r})
    return pd.DataFrame(rows)


def key_numbers(sweep: Optional[pd.DataFrame], dose: Optional[pd.DataFrame],
                null: Optional[pd.DataFrame], gate: Optional[pd.DataFrame], *,
                model: str = "mistral", **kw) -> pd.DataFrame:
    cfg = MODELS[model]
    p1, p2 = cfg["peaks"]
    b2lo, b2hi = cfg["band2"]
    tail_lo = cfg["last"] - 6
    out: List[Dict[str, object]] = []

    def add(key, value, lo=np.nan, hi=np.nan, source=""):
        out.append({"key": key, "value": value, "lo": lo, "hi": hi, "source": source})

    if dose is not None:
        src = "dose"
        for layer in sorted(dose["layer"].unique()):
            for alpha in sorted(dose["alpha"].unique()):
                for arm in sorted(dose["arm"].unique()):
                    r = cell_effect(_pivot(dose, layer, arm, alpha), **kw)
                    add(f"{arm} L{layer} a={alpha:g}", r["e"], r["lo"], r["hi"], src)
                    if alpha == 1.0:
                        add(f"{arm} L{layer} flip rate (LD<0)", r["flip_rate"], source=src)
                        add(f"{arm} L{layer} flip rate among clean-correct", r["flip_rate_clean_correct"], source=src)
                        add(f"{arm} L{layer} mean |dLD| (logits)", r["mean_abs_dld"], source=src)
        a1 = {L: _pivot(dose, L, "equalise", 1.0) for L in (p1, p2)}
        add(f"equalise L{p1}/L{p2} (a=1)", *joint_ratio(a1[p1], a1[p2], **kw), source=src)
        for L in (p1, p2):
            add(f"swap/equalise L{L} (a=1)", *joint_ratio(_pivot(dose, L, "swap", 1.0), a1[L], **kw), source=src)
        for L in (p1, p2):
            e = [cell_effect(_pivot(dose, L, "equalise", a), n_boot=1)["e"]
                 for a in sorted(dose["alpha"].unique())]
            al = np.array(sorted(dose["alpha"].unique()))
            slope = float(np.sum(al * e) / np.sum(al * al))          # line through the origin
            resid = np.array(e) - slope * al
            add(f"equalise L{L} dose: max |resid| from line through 0", float(np.abs(resid).max()), source=src)
        base = dose.drop_duplicates("row_id")
        add("share of turns with LD_clean < 0 (flip baseline)", float((base["ld_clean"] < 0).mean()), source=src)
        add("LD_clean mean", float(base["ld_clean"].mean()), source=src)
        add("LD_corrupt mean", float(base["ld_corrupt"].mean()), source=src)
        add("denominator mean (LD_clean - LD_corrupt)",
            float((base["ld_clean"] - base["ld_corrupt"]).mean()), source=src)
        add("n turns (dose)", int(base["row_id"].nunique()), source=src)

    if null is not None:
        src = "random_qwen null"
        add("n turns (null)", int(null["row_id"].nunique()), source=src)
        for L in sorted(null["layer"].unique()):
            r = cell_effect(_pivot(null, L, "equalise", 1.0), **kw)
            add(f"null equalise L{L} mean |dLD| (logits)", r["mean_abs_dld"], source=src)
            add(f"null equalise L{L} e (ill-conditioned)", r["e"], r["lo"], r["hi"], src)
        base = null.drop_duplicates("row_id")
        add("null denominator mean", float((base["ld_clean"] - base["ld_corrupt"]).mean()), source=src)
        if dose is not None:
            for L in (p1, p2):
                t = cell_effect(_pivot(dose, L, "equalise", 1.0), n_boot=1)["mean_abs_dld"]
                n_ = cell_effect(_pivot(null, L, "equalise", 1.0), n_boot=1)["mean_abs_dld"]
                add(f"trained/null mean |dLD| ratio L{L}", t / n_, source="dose vs null")

    if gate is not None:
        src = "gate (with_social)"
        g = gate[gate["alpha"] == 0.0]
        add("G1 max |LD_int - LD_clean| at a=0",
            float((g["ld_intervened"] - g["ld_clean"]).abs().max()), source=src)
        for arm in ("equalise", "displacement"):
            c = _pivot(gate, p1, arm, 1.0)
            add(f"G4 {arm} L{p1} share |dLD|>1", float(((c["ld_clean"] - c["ld_intervened"]).abs() > 1).mean()),
                source=src)
        add("n turns (gate)", int(gate["row_id"].nunique()), source=src)

    if sweep is not None:
        src = "sweep"
        sw = all_cells(sweep[np.isclose(sweep["alpha"], 1.0)], "sweep", **kw)
        eq = sw[sw["arm"] == "equalise"].set_index("layer")
        peak = int(eq["e"].idxmax())
        add("equalise peak layer", peak, source=src)
        near = {L for p in (p1, p2) for L in (p - 2, p - 1, p, p + 1, p + 2)} | {peak}
        for L in sorted(L for L in near if L in eq.index):
            add(f"sweep equalise L{L}", eq.loc[L, "e"], eq.loc[L, "lo"], eq.loc[L, "hi"], src)
        add(f"sweep equalise max |e| L{tail_lo}-{cfg['last']}", float(eq.loc[tail_lo:, "e"].abs().max()), source=src)
        hump2 = eq.loc[b2lo:b2hi, "e"]
        add("sweep equalise hump-2 max layer", int(hump2.idxmax()), source=src)
        add("sweep equalise hump-2 max", float(hump2.max()), source=src)
        dis = sw[sw["arm"] == "displacement"]
        add("sweep displacement max |e| (any layer)", float(dis["e"].abs().max()), source=src)
        ht = sw[(sw["arm"] == "hold_target") & sw["layer"].between(p1, p1 + 4)]
        add(f"sweep hold_target min e L{p1}-{p1 + 4}", float(ht["e"].min()), source=src)
        add(f"sweep hold_target max e L{p1}-{p1 + 4}", float(ht["e"].max()), source=src)
        for L in (p1, p2):
            add(f"sweep displacement L{L}", *(sw[(sw["arm"] == "displacement") & (sw["layer"] == L)]
                                               [["e", "lo", "hi"]].iloc[0]), source=src)
            add(f"sweep swap L{L}", *(sw[(sw["arm"] == "swap") & (sw["layer"] == L)]
                                       [["e", "lo", "hi"]].iloc[0]), source=src)
        sp = sw[sw["arm"] == "swap"].set_index("layer")
        add(f"sweep swap L{peak}", sp.loc[peak, "e"], sp.loc[peak, "lo"], sp.loc[peak, "hi"], src)
        add(f"sweep swap L{p1} flip rate (LD<0)", sp.loc[p1, "flip_rate"], source=src)
        add(f"sweep equalise L{p1} flip rate (LD<0)", eq.loc[p1, "flip_rate"], source=src)
        add(f"sweep swap L{peak} flip rate among clean-correct", sp.loc[peak, "flip_rate_clean_correct"], source=src)
        add(f"sweep equalise L{peak} flip rate among clean-correct", eq.loc[peak, "flip_rate_clean_correct"], source=src)
        s1 = sweep[np.isclose(sweep["alpha"], 1.0)]
        add(f"swap/equalise L{peak}", *joint_ratio(_pivot(s1, peak, "swap", 1.0),
                                                     _pivot(s1, peak, "equalise", 1.0), **kw), source=src)
        add(f"L{p2}/L{peak} equalise", *joint_ratio(_pivot(s1, p2, "equalise", 1.0),
                                                   _pivot(s1, peak, "equalise", 1.0), **kw), source=src)
        add(f"L{p1}/L{p2} equalise (sweep)", *joint_ratio(_pivot(s1, p1, "equalise", 1.0),
                                                     _pivot(s1, p2, "equalise", 1.0), **kw), source=src)
        add("n turns (sweep)", int(s1["row_id"].nunique()), source=src)
    return pd.DataFrame(out)


def _maybe(path: str) -> Optional[pd.DataFrame]:
    return read_equalise(path) if os.path.exists(path) else None


def _first(*paths: str) -> str:
    """The first of ``paths`` that exists, else the first (reported as missing)."""
    return next((p for p in paths if os.path.exists(p)), paths[0])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--model", default="mistral", choices=sorted(MODELS))
    ap.add_argument("--condition", default="no_social")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--strict", action="store_true", help="fail if the sweep file is missing")
    a = ap.parse_args(argv)
    od, cond, m = a.output_dir, a.condition, a.model
    md = os.path.join(od, f"{m}_outputs")
    paths = {
        "sweep": os.path.join(md, f"{m}_causal_equalise_sweep_{cond}.parquet"),
        "dose": _first(os.path.join(md, f"{m}_causal_equalise_dose_{cond}.parquet"),
                       os.path.join(md, f"{m}_causal_equalise_{cond}.parquet")),
        "gate": _first(os.path.join(md, f"{m}_causal_equalise_gate_with_social.parquet"),
                       os.path.join(md, f"{m}_causal_equalise_with_social.parquet"),
                       os.path.join(md, f"{m}_causal_equalise_gate_{cond}.parquet")),
    }
    # The random-init null was run at Mistral's two peak layers only.
    if m == "mistral":
        paths["null"] = os.path.join(od, "random_qwen_outputs", f"random_qwen_causal_equalise_{cond}.parquet")
    data = {k: _maybe(p) for k, p in paths.items()}
    for k, p in paths.items():
        print(f"{k:6s} {'ok     ' if data[k] is not None else 'MISSING'} {p}", file=sys.stderr)
    if data["sweep"] is None and a.strict:
        raise SystemExit("sweep parquet missing (--strict)")
    kw = {"n_boot": a.n_boot, "seed": a.seed}
    cells = pd.concat([all_cells(d, k, **kw) for k, d in data.items() if d is not None], ignore_index=True)
    keys = key_numbers(data["sweep"], data["dose"], data.get("null"), data["gate"], model=m, **kw)
    os.makedirs(os.path.join(od, "analysis"), exist_ok=True)
    tag = "" if m == "mistral" else f"{m}_"
    cpath = os.path.join(od, "analysis", f"equalise_cells_{tag}{cond}.csv")
    kpath = os.path.join(od, "analysis", f"equalise_key_numbers_{tag}{cond}.csv")
    cells.to_csv(cpath, index=False)
    keys.to_csv(kpath, index=False)
    with pd.option_context("display.max_rows", 500, "display.width", 160):
        print(keys.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"wrote {cpath}\nwrote {kpath}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
