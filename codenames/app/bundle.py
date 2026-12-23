"""Assemble the workbench's static JSON bundle from the local ``output/`` tree.

Entry point: ``python -m codenames.app.build`` (see ``build.py``); file layout
and every field are documented in ``schema.py``. This module only reads
research outputs and calls the package's own analysis code; it never loads a
model. Inputs that are missing are recorded in the manifest (``missing``) and
the corresponding fields are omitted, never filled in.
"""

from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import transforms as T
from .schema import SCHEMA_VERSION

CONDITION = "no_social"
SEED = 2026


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    hf_id: str
    strategy: str
    n_layers: int            # transformer blocks; hidden states are 0..n_layers
    peaks: Tuple[int, int]   # the two cosine top-1 peaks (equalise_summary.MODELS)

    @property
    def n_states(self) -> int:
        return self.n_layers + 1


MODELS: Dict[str, ModelSpec] = {
    "mistral": ModelSpec("mistral", "Mistral-7B-Instruct-v0.2",
                         "mistralai/Mistral-7B-Instruct-v0.2", "mistral_inst", 32, (5, 23)),
    "qwen": ModelSpec("qwen", "Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct",
                      "chatml", 28, (9, 22)),
    "llama": ModelSpec("llama", "Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct",
                       "llama3", 32, (5, 22)),
}

# The two seeded draws the causal runs use (runner._sample): the confirmatory
# 1,500-turn draw that excludes the 150-turn pilot draw, and the pilot draw
# itself (gate runs). Pairs are rebuilt per draw and matched to each file.
DRAWS = {"confirmatory": (1500, 150), "pilot": (150, 0)}

ROTATION_ARMS = ("equalise", "hold_target", "swap", "displacement")


# ---------------------------------------------------------------------------
# Source discovery
# ---------------------------------------------------------------------------


@dataclass
class Sources:
    output_dir: str
    model: str
    used: Dict[str, str] = field(default_factory=dict)
    missing: List[str] = field(default_factory=list)

    def path(self, name: str) -> str:
        return os.path.join(self.output_dir, f"{self.model}_outputs", name)

    def get(self, role: str, *names: str, required_note: str = "") -> Optional[str]:
        """First existing file among ``names`` (model dir) or None (recorded)."""
        for n in names:
            p = n if os.path.isabs(n) or n.startswith(self.output_dir) else self.path(n)
            if os.path.exists(p):
                self.used[role] = p
                return p
        self.missing.append(f"{role}: {names[0]}" + (f" ({required_note})" if required_note else ""))
        return None


def _file_record(path: str) -> Dict[str, object]:
    st = os.stat(path)
    return {"path": path, "bytes": int(st.st_size),
            "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))}


# ---------------------------------------------------------------------------
# Corpus, generations, pairs
# ---------------------------------------------------------------------------


def load_corpus(output_dir: str) -> pd.DataFrame:
    from ..data import load_dataset

    return load_dataset(os.path.join(output_dir, "clue_generation.csv"))


def load_tokenizer(spec: ModelSpec):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(spec.hf_id, local_files_only=True)


def make_prompt_fn(corpus: pd.DataFrame, tokenizer, spec: ModelSpec):
    from ..prompts import build_prompt

    by = corpus.set_index("row_id")

    def prompt(row_id: int, hint: str) -> str:
        return build_prompt(hint=str(hint), candidates=list(by.loc[row_id, "candidates"]),
                            giver_features={}, use_social_context=False,
                            tokenizer=tokenizer, chat_template_strategy=spec.strategy)[0]
    return prompt


def reconstruct_pairs(output_dir: str, tokenizer, prompt_fn, draw: Tuple[int, int]
                      ) -> pd.DataFrame:
    """The (clean, donor) pairs the causal stages actually used.

    ``causal.stages._Context`` builds its pairs with ``prompt_length_fn`` (a
    donor is kept only if the assembled prompts match in length). The saved
    ``*_causal_pairs_*.csv`` comes from ``causal-extract``, which builds them
    WITHOUT that function, so its donors differ on ~98% of turns; the
    patching and rotation runs never read it. Rebuilt here with the stage's
    own recipe (tokenizer only), and checked against the rotation file's
    stored donor cosines in validation.
    """
    from ..causal.pairs import build_pair_table
    from ..causal.runner import _sample

    n, pilot = draw
    df = _sample(os.path.join(output_dir, "clue_generation.csv"), n, SEED, exclude_pilot_n=pilot)
    hint_tokens = {int(r.row_id): len(tokenizer.encode(str(r.output), add_special_tokens=False))
                   for r in df.itertuples()}
    plen = lambda rid, h: len(tokenizer.encode(prompt_fn(rid, h), add_special_tokens=False))
    return build_pair_table(df, hint_tokens, seed=SEED, match_length=True, prompt_length_fn=plen)


# ---------------------------------------------------------------------------
# Patching grid
# ---------------------------------------------------------------------------

GRID_FILES = {
    # (run tag, direction) -> (grid file, nulls file)
    ("base", "denoise"): ("{m}_causal_effects_grid_counterfactual_{c}.parquet",
                          "{m}_causal_nulls_counterfactual_{c}.parquet"),
    ("base", "noise"): ("{m}_causal_effects_grid_counterfactual_{c}_noise.parquet",
                        "{m}_causal_nulls_counterfactual_{c}_noise.parquet"),
    ("untested", "noise"): ("{m}_causal_effects_grid_counterfactual_untested_{c}_noise.parquet",
                            "{m}_causal_nulls_counterfactual_untested_{c}_noise.parquet"),
    ("untested", "denoise"): ("{m}_causal_effects_grid_counterfactual_untested_{c}.parquet",
                              "{m}_causal_nulls_counterfactual_untested_{c}.parquet"),
}


def load_grids(src: Sources) -> Dict[Tuple[str, str], Tuple[pd.DataFrame, pd.DataFrame]]:
    out = {}
    for (run, direction), (gname, nname) in GRID_FILES.items():
        g = src.path(gname.format(m=src.model, c=CONDITION))
        n = src.path(nname.format(m=src.model, c=CONDITION))
        if os.path.exists(g) and os.path.exists(n):
            src.used[f"patching {run} {direction}"] = g
            src.used[f"patching nulls {run} {direction}"] = n
            out[(run, direction)] = (pd.read_parquet(g), pd.read_parquet(n))
        elif run == "base":
            src.missing.append(f"patching {run} {direction}: {os.path.basename(g)}")
    return out


def patching_aggregates(grids, spec: ModelSpec, n_boot: int) -> Dict[str, object]:
    """Per (direction, role, layer): mean effect, turn-bootstrap CI, BH, the
    count-matched random-site null and its paired contrast, from
    ``causal.analysis.analyze_grid`` (one call per run, each with its own
    nulls); plus the pooled null per layer."""
    from ..causal.analysis import analyze_grid

    out: Dict[str, object] = {"layers": list(range(spec.n_states)), "n_boot": n_boot}
    for direction in ("denoise", "noise"):
        roles: Dict[str, object] = {}
        pooled: Dict[str, List] = {}
        perm: Dict[str, float] = {}
        n_turns = None
        for run in ("base", "untested"):
            if (run, direction) not in grids:
                continue
            grid, nulls = grids[(run, direction)]
            grid = grid[grid["width"] == 1]
            nulls = nulls[nulls["width"] == 1]
            n_turns = int(grid["row_id"].nunique()) if n_turns is None else n_turns
            table = analyze_grid(grid, nulls, n_boot=n_boot, n_perm=1000, seed=SEED)
            perm[run] = float(table["perm_threshold"].iloc[0])
            for role, t in table.groupby("role"):
                t = t.set_index("layer").reindex(out["layers"])
                roles[role] = {
                    "run": run,
                    "mean": T.rnd_list(t["mean_effect"], 4),
                    "lo": T.rnd_list(t["ci_low"], 4), "hi": T.rnd_list(t["ci_high"], 4),
                    "n": [int(v) if np.isfinite(v) else 0 for v in t["n_turns"].to_numpy(float)],
                    "null_matched": T.rnd_list(t["random_site_mean"], 4),
                    "minus_null": T.rnd_list(t["paired_diff"], 4),
                    "beats_null": [bool(v) for v in t["beats_random_site"].fillna(False)],
                    "survives_fdr": [bool(v) for v in t["survives_fdr"].fillna(False)],
                    "exceeds_perm": [bool(v) for v in t["exceeds_perm_threshold"].fillna(False)],
                }
            # The ledger's "pooled per layer" null: the mean over this run's role
            # cells of each cell's count-matched random-site mean.
            pooled[run] = T.rnd_list(table.groupby("layer")["random_site_mean"].mean()
                                     .reindex(out["layers"]), 4)
        if roles:
            out[direction] = {"n_turns": n_turns, "roles": roles,
                              "null_pooled": pooled, "perm_threshold": perm}
    return out


def patching_board(grids, row_id: int) -> Optional[Dict[str, object]]:
    res: Dict[str, object] = {}
    n_pos: Dict[str, int] = {}
    for (run, direction), (grid, nulls) in grids.items():
        g = grid[(grid["row_id"] == row_id) & (grid["width"] == 1)]
        if g.empty:
            continue
        d = res.setdefault(direction, {})
        for role, gr in g.groupby("role"):
            gr = gr.sort_values("layer")
            d[role] = T.rnd_list(gr["effect"], 4)
            n_pos[role] = int(gr["n_positions"].iloc[0])
        nl = nulls[(nulls["row_id"] == row_id) & (nulls["width"] == 1)]
        if not nl.empty:
            nd = res.setdefault(f"null_{direction}", {})
            for k, gr in nl.groupby("matched_n"):
                gr = gr.sort_values("layer")
                nd[f"{run}:{int(k)}"] = {"matched_roles": str(gr["matched_roles"].iloc[0]),
                                         "n_positions": int(gr["n_positions"].iloc[0]),
                                         "effect": T.rnd_list(gr["effect"], 4)}
    if not res:
        return None
    res["n_positions"] = n_pos
    return res


# ---------------------------------------------------------------------------
# Rotation
# ---------------------------------------------------------------------------


def load_rotation(src: Sources) -> Dict[str, pd.DataFrame]:
    m, c = src.model, CONDITION
    files = {
        "sweep": [f"{m}_causal_equalise_sweep_{c}.parquet"],
        "dose": [f"{m}_causal_equalise_dose_{c}.parquet", f"{m}_causal_equalise_{c}.parquet"],
        "cum": [f"{m}_causal_equalise_cum_matched_{c}.parquet", f"{m}_causal_equalise_cum_{c}.parquet"],
        "persist": [f"{m}_causal_equalise_persist_{c}.parquet"],
        "gate": [f"{m}_causal_equalise_gate_{c}.parquet"],
    }
    out = {}
    for kind, names in files.items():
        p = src.get(f"rotation {kind}", *names)
        if p:
            out[kind] = pd.read_parquet(p)
    return out


def _cells_by_arm(df: pd.DataFrame, n_boot: int) -> Dict[str, object]:
    from ..analysis.equalise_summary import all_cells

    cells = all_cells(df, "x", n_boot=n_boot, seed=SEED)
    res: Dict[str, object] = {}
    for alpha, ca in cells.groupby("alpha"):
        akey = f"{alpha:g}"
        for arm, g in ca.groupby("arm"):
            g = g.sort_values("layer")
            res.setdefault(akey, {})[arm] = {
                "layer": [int(v) for v in g["layer"]],
                "e": T.rnd_list(g["e"], 6), "lo": T.rnd_list(g["lo"], 6),
                "hi": T.rnd_list(g["hi"], 6), "n": [int(v) for v in g["n"]],
                "flip_rate": T.rnd_list(g["flip_rate"], 4),
                "flip_rate_clean_correct": T.rnd_list(g["flip_rate_clean_correct"], 4),
                "mean_abs_dld": T.rnd_list(g["mean_abs_dld"], 4),
            }
    return res


def rotation_aggregates(rot: Dict[str, pd.DataFrame], spec: ModelSpec, output_dir: str,
                        n_boot: int, n_boot_small: int, notes: List[str]) -> Dict[str, object]:
    from ..analysis.equalise_summary import key_numbers

    out: Dict[str, object] = {"arms": list(ROTATION_ARMS), "effect_unit": "fraction",
                              "n_boot": n_boot}
    for kind in ("sweep", "dose", "cum", "gate"):
        if kind not in rot:
            continue
        df = rot[kind]
        nb = n_boot if kind in ("sweep", "dose") else n_boot_small
        base = df.drop_duplicates("row_id")
        block = {"n_turns": int(df["row_id"].nunique()), "n_boot": nb,
                 "layers": sorted(int(v) for v in df["layer"].unique()),
                 "alphas": sorted(float(v) for v in df["alpha"].unique()),
                 "cells": _cells_by_arm(df, nb),
                 "ld_clean_mean": T.rnd(base["ld_clean"].mean(), 4),
                 "ld_corrupt_mean": T.rnd(base["ld_corrupt"].mean(), 4),
                 "denominator_mean": T.rnd((base["ld_clean"] - base["ld_corrupt"]).mean(), 4),
                 "share_ld_clean_negative": T.rnd((base["ld_clean"] < 0).mean(), 4)}
        if kind == "cum":
            valid, why = T.cumulative_control_valid(df)
            block["displacement_control_valid"] = valid
            block["displacement_control_note"] = why
            block["layer_last"] = int(df["layer_last"].max())
            if not valid:
                notes.append(f"{spec.key}: cumulative displacement control INVALID ({why})")
        if kind == "gate":
            block["note"] = ("method gate on the 150-turn pilot draw; alpha 0 is the identity "
                             "check, not an effect")
        per = T.persistence_summary(df)
        if per:
            block["persistence"] = T.jsonable(per, 4)
        out[kind] = block
    if "persist" in rot:
        out["persist"] = {"n_turns": int(rot["persist"]["row_id"].nunique()),
                          "start_layers": sorted(int(v) for v in rot["persist"]["layer"].unique()),
                          "persistence": T.jsonable(T.persistence_summary(rot["persist"]), 4)}
    null = None
    if spec.key == "mistral":
        p = os.path.join(output_dir, "random_qwen_outputs", f"random_qwen_causal_equalise_{CONDITION}.parquet")
        if os.path.exists(p):
            null = pd.read_parquet(p)
    if "sweep" in rot or "dose" in rot:
        keys = key_numbers(rot.get("sweep"), rot.get("dose"), null, None, model=spec.key,
                           n_boot=n_boot, seed=SEED)
        out["key_numbers"] = [{"key": r.key, "value": T.rnd(r.value, 6), "lo": T.rnd(r.lo, 6),
                               "hi": T.rnd(r.hi, 6), "source": r.source}
                              for r in keys.itertuples(index=False)]
    if "sweep" in rot:
        ow = overwrite_reference(rot["sweep"], spec, output_dir, n_boot_small)
        if ow:
            out["overwrite"] = ow
    return out


def overwrite_reference(sweep: pd.DataFrame, spec: ModelSpec, output_dir: str,
                        n_boot: int) -> Optional[Dict[str, object]]:
    """The paper's overwrite reference: the share of the logit difference removed when every
    candidate span is replaced by its corrupted-run state (untested grid, noise direction,
    role cand_all), put on the rotation's scale: ratio of sums over turns,
    sum(effect_i * D_i) / sum(D_i), with D_i = LD_clean - LD_corrupt from the rotation sweep,
    on the turns present in both runs (NUMBERS.md, "Overwrite reference")."""
    p = os.path.join(output_dir, f"{spec.key}_outputs",
                     f"{spec.key}_causal_effects_grid_counterfactual_untested_{CONDITION}_noise.parquet")
    if not os.path.exists(p):
        return None
    g = pd.read_parquet(p, columns=["row_id", "layer", "role", "effect"])
    g = g[g["role"] == "cand_all"]
    d = (sweep.drop_duplicates("row_id").set_index("row_id")
         .eval("ld_clean - ld_corrupt").rename("D"))
    g = g.join(d, on="row_id", how="inner").dropna(subset=["effect", "D"])
    if g.empty:
        return None
    ids = np.sort(g["row_id"].unique())
    rng = np.random.default_rng(SEED)
    draws = [rng.choice(len(ids), len(ids)) for _ in range(n_boot)]
    layers, mean, lo, hi = [], [], [], []
    for L, x in g.groupby("layer"):
        x = x.set_index("row_id").reindex(ids)
        num, den = (x["effect"] * x["D"]).to_numpy(), x["D"].to_numpy()
        ok = ~np.isnan(num)
        val = 100 * num[ok].sum() / den[ok].sum()
        bs = []
        for b in draws:
            nb, db = num[b], den[b]
            m = ~np.isnan(nb)
            bs.append(100 * nb[m].sum() / db[m].sum())
        layers.append(int(L)); mean.append(T.rnd(val, 4))
        lo.append(T.rnd(np.percentile(bs, 2.5), 4)); hi.append(T.rnd(np.percentile(bs, 97.5), 4))
    return {"role": "cand_all", "unit": "percent", "n_turns": int(len(ids)), "n_boot": n_boot,
            "layers": layers, "cand_all": mean, "lo": lo, "hi": hi}


_ROT_COLS = ("cos_target_before", "cos_target_after", "cos_donor_before", "cos_donor_after",
             "cos_pool_mean_before")


def _persist_cols(df: pd.DataFrame) -> List[str]:
    return [f"{n}_{h}{s}" for h in T.HORIZONS for n in T.PERSIST_NAMES for s in ("", "_clean")
            if f"{n}_{h}{s}" in df.columns]


def rotation_board(rot: Dict[str, pd.DataFrame], row_id: int) -> Optional[Dict[str, object]]:
    res: Dict[str, object] = {}
    for kind, df in rot.items():
        g = df[df["row_id"] == row_id]
        if g.empty:
            continue
        first = g.iloc[0]
        res.setdefault("ld_clean", T.rnd(first["ld_clean"], 4))
        res.setdefault("ld_corrupt", T.rnd(first["ld_corrupt"], 4))
        pcols = _persist_cols(g)
        if kind == "sweep":                      # the alpha = 1 sweep; dose holds the rest
            g = g[np.isclose(g["alpha"], 1.0)]
        arms = {}
        for arm, ga in g.groupby("arm"):
            ga = ga.sort_values(["layer", "alpha"])
            rec = {"layer": [int(v) for v in ga["layer"]],
                   "alpha": T.rnd_list(ga["alpha"], 4),
                   "ld_intervened": T.rnd_list(ga["ld_intervened"], 4),
                   "share": T.rnd_list(T.per_turn_share(ga["ld_clean"], ga["ld_corrupt"],
                                                        ga["ld_intervened"]), 5)}
            for c in _ROT_COLS:
                rec[c] = T.rnd_list(ga[c], 4)
            for c in ("layer_last", "moved_total"):
                if c in ga:
                    rec[c] = T.rnd_list(ga[c].astype(float), 4)
            for c in pcols:
                if c.startswith("target_top1"):
                    rec[c] = [None if pd.isna(v) else bool(v) for v in ga[c]]
                else:
                    rec[c] = T.rnd_list(ga[c].astype(float), 4)
            arms[arm] = rec
        res[kind] = arms
    return res or None


# ---------------------------------------------------------------------------
# Lens (per turn, from the answer-position dump)
# ---------------------------------------------------------------------------


def load_readout_f16(path: str):
    """``lens.apply.Readout`` with the lm_head kept in its stored float16
    (scoring casts the needed rows to float32, as ``load_readout`` would)."""
    from ..lens.apply import Readout

    z = np.load(path, allow_pickle=False)
    return Readout(norm_weight=z["norm_weight"].astype(np.float32),
                   lm_head=z["lm_head_weight"], eps=float(z["eps"]))


def load_translators(path: str):
    """``TunedLens`` without the float32 copy ``TunedLens.load`` makes of an
    already-float32 2 GB matrix (memory), same values."""
    from ..lens.tuned import TunedLens

    z = np.load(path)
    A = z["A"]
    A = A if A.dtype == np.float32 else A.astype(np.float32)
    b = z["b"].astype(np.float32)
    return TunedLens(A=A, b=b)


def lens_per_turn(src: Sources, spec: ModelSpec, corpus: pd.DataFrame, tokenizer,
                  showcase: Sequence[int], top_k: int, log) -> Optional[Dict[str, object]]:
    """Raw and tuned candidate scores at p_read for every resolved turn, plus
    the top-``top_k`` vocabulary tokens for the showcase turns."""
    dump = src.get("lens answer dump", f"{spec.key}_lens_answer_{CONDITION}_f16.npy",
                   required_note="Drive-only; download to compute per-turn lens")
    index_p = src.get("lens answer index", f"{spec.key}_lens_answer_index_{CONDITION}.csv")
    readout_p = src.get("lens readout", f"{spec.key}_lens_readout_f16.npz")
    trans_p = src.get("tuned lens translators", f"{spec.key}_lens_translators.npz")
    if not (dump and index_p and readout_p):
        return None
    full_index = pd.read_csv(index_p)
    index = full_index[~full_index["p_star_missing"].astype(bool)]
    mm = np.load(dump, mmap_mode="r")
    readout = load_readout_f16(readout_p)
    by = corpus.set_index("row_id")
    row_ids = [int(r) for r in index["row_id"]]
    board_idx = index["board_idx"].to_numpy()
    tables = T.CandidateTables(tokenizer, {r: list(by.loc[r, "candidates"]) for r in row_ids})
    show_set = set(showcase)
    show = [r for r in row_ids if r in show_set]          # board_idx order
    show_bidx = index.set_index("row_id").loc[show, "board_idx"].to_numpy() if show else []

    def block(bidx: np.ndarray) -> np.ndarray:
        """States of these boards (sorted board_idx), read as one contiguous slab."""
        lo, hi = int(bidx.min()), int(bidx.max()) + 1
        if hi - lo > 2 * len(bidx):          # sparse: one contiguous board at a time
            return np.stack([np.asarray(mm[int(b)], dtype=np.float32) for b in bidx])
        slab = np.asarray(mm[lo:hi], dtype=np.float32)
        return slab[bidx - lo]

    result: Dict[str, object] = {"row_ids": row_ids, "p_read": dict(zip(index["row_id"].astype(int),
                                                                      index["p_read"].astype(int))),
                                 "p_star": dict(zip(index["row_id"].astype(int),
                                                    index["p_star"].astype(int))),
                                 "board_idx": dict(zip(index["row_id"].astype(int),
                                                       index["board_idx"].astype(int)))}
    lenses = [("raw", None)]
    translators = None
    if trans_p:
        translators = load_translators(trans_p)
        lenses.append(("tuned", translators))
    for name, tr in lenses:
        t0 = time.time()
        result[name] = T.score_boards(lambda i0, i1: block(board_idx[i0:i1]), row_ids, tables,
                                      readout, spec.n_states, tr, chunk=256)
        log(f"    lens {name}: scored {len(row_ids)} turns x {spec.n_states} states "
            f"in {time.time() - t0:.0f}s")
        if top_k and show:
            t0 = time.time()
            ids = np.zeros((len(show), spec.n_states, top_k), dtype=np.int64)
            vals = np.zeros((len(show), spec.n_states, top_k), dtype=np.float32)
            for j0 in range(0, len(show), 256):
                slab = block(show_bidx[j0:j0 + 256])
                for layer in range(spec.n_states):
                    i, v = T.top_vocab(slab[:, layer, :], readout, layer, spec.n_states,
                                       k=top_k, translators=tr)
                    ids[j0:j0 + 256, layer], vals[j0:j0 + 256, layer] = i, v
                del slab
            uniq = np.unique(ids)
            text = {int(t): tokenizer.decode([int(t)]) for t in uniq}
            result[f"{name}_top"] = {r: [[[text[int(ids[j, l, k])], round(float(vals[j, l, k]), 2)]
                                           for k in range(top_k)] for l in range(spec.n_states)]
                                     for j, r in enumerate(show)}
            log(f"    lens {name}: top-{top_k} vocab for {len(show)} turns in {time.time() - t0:.0f}s")
    result["tables"] = tables
    result["_check"] = (dump, full_index, readout, translators)
    return result


def lens_check_against_apply(lens, corpus, tokenizer, n: int = 40) -> Dict[str, object]:
    """Max |score difference| between the vectorised scorer and
    ``lens.apply.compute_scores`` on ``n`` turns (raw and tuned), and rank
    agreement."""
    from ..lens.apply import Readout, compute_scores

    dump, full_index, readout, translators = lens["_check"]
    resolved = full_index[~full_index["p_star_missing"].astype(bool)]
    keep = set(resolved["row_id"].astype(int).iloc[:: max(1, len(resolved) // n)][:n])
    full = full_index.copy()
    full["ok"] = full["row_id"].isin(keep) & ~full["p_star_missing"].astype(bool)
    full = full[full["board_idx"] <= full.loc[full["ok"], "board_idx"].max()]
    ro32 = Readout(norm_weight=readout.norm_weight, lm_head=readout.lm_head, eps=readout.eps)
    out = {}
    for name, tr in (("raw", None), ("tuned", translators)):
        if name == "tuned" and tr is None:
            continue
        ref = compute_scores(dump, full, corpus, tokenizer, ro32, name, translators=tr)
        by = corpus.set_index("row_id")
        worst, rank_mismatch = 0.0, 0
        for (rid, layer), g in ref.groupby(["row_id", "layer"]):
            cands = list(by.loc[rid, "candidates"])
            mine = lens[name][int(rid)][:, int(layer)]
            ref_s = g.set_index("word").loc[cands, "score"].to_numpy(float)
            worst = max(worst, float(np.nanmax(np.abs(mine - ref_s))))
            mine_r = T.ranks_from_scores(mine)
            rank_mismatch += int((mine_r != g.set_index("word").loc[cands, "rank"].to_numpy()).sum())
        out[name] = {"n_turns": len(keep), "max_abs_score_diff": worst,
                     "rank_mismatches": rank_mismatch}
    return out


def lens_curves_from_scores(lens, corpus, spec: ModelSpec) -> Dict[str, List[float]]:
    """Top-1 (a target ranked first among candidates) per layer, over the
    resolved turns: the quantity ``lens.analysis.layer_curves`` reports."""
    by = corpus.set_index("row_id")
    out = {}
    for name in ("raw", "tuned"):
        if name not in lens:
            continue
        hits = np.zeros(spec.n_states)
        for r in lens["row_ids"]:
            cands = list(by.loc[r, "candidates"])
            tset = set(by.loc[r, "targets"])
            sc = lens[name][r]
            for layer in range(spec.n_states):
                rk = T.ranks_from_scores(sc[:, layer])
                top = np.flatnonzero(rk == 1)
                hits[layer] += float(top.size > 0 and cands[int(top[0])] in tset)
        out[name] = (hits / len(lens["row_ids"])).tolist()
    return out


# ---------------------------------------------------------------------------
# Small CSV aggregates
# ---------------------------------------------------------------------------


def _curve(df: pd.DataFrame, cols: Sequence[str], nd: int = 4) -> Dict[str, list]:
    df = df.sort_values("layer")
    out = {"layer": [int(v) for v in df["layer"]]}
    for c in cols:
        if c in df.columns:
            out[c] = T.rnd_list(df[c], nd)
    return out


def lens_aggregates(src: Sources, output_dir: str, spec: ModelSpec) -> Dict[str, object]:
    la = os.path.join(output_dir, "lens_analysis")
    out: Dict[str, object] = {}

    def read(name):
        p = os.path.join(la, name)
        if os.path.exists(p):
            src.used[f"lens {name}"] = p
            return pd.read_csv(p)
        src.missing.append(f"lens aggregate {name}")
        return None

    curves = read(f"lens_curves_answer_{CONDITION}.csv")
    if curves is not None:
        c = curves[curves["model"] == spec.key]
        out["answer"] = {lens: _curve(g, ["top1", "ci_lo", "ci_hi", "mrr", "n"])
                         for lens, g in c.groupby("lens")}
        rq = curves[curves["model"] == "random_qwen"]
        if spec.key == "qwen" and not rq.empty:
            out["random_init"] = {"model": "random_qwen",
                                  **{lens: _curve(g, ["top1", "ci_lo", "ci_hi", "n"])
                                     for lens, g in rq.groupby("lens")}}
    sh = read(f"lens_shuffle_control_answer_{CONDITION}.csv")
    if sh is not None:
        s = sh[sh["model"] == spec.key]
        out["shuffle"] = {lens: _curve(g, ["top1", "top1_p97_5"]) for lens, g in s.groupby("lens")}
    tr = read(f"lens_trained_vs_random_answer_{CONDITION}.csv")
    if tr is not None:
        t = tr[tr["model"] == spec.key]
        out["trained_vs_random"] = {lens: _curve(g, ["top1_trained", "top1_random", "random_ci_hi",
                                                     "delta", "exceeds_random_ci"])
                                    for lens, g in t.groupby("lens")}
    cal = read(f"lens_calibration_answer_{CONDITION}.csv")
    if cal is not None:
        r = cal[cal["model"] == spec.key]
        if not r.empty:
            out["calibration"] = T.jsonable(r.iloc[0].drop(labels=["model"]).to_dict(), 4)
    for ch in ("hint", "cand_target"):
        p = os.path.join(la, f"lens_curves_{ch}_{CONDITION}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d = d[d["model"] == spec.key]
            if not d.empty:
                src.used[f"lens curves {ch}"] = p
                out.setdefault("matched_position", {})[ch] = {
                    lens: _curve(g, ["top1", "ci_lo", "ci_hi", "n"]) for lens, g in d.groupby("lens")}
    return out


def attention_aggregate(src: Sources, output_dir: str, spec: ModelSpec):
    p = os.path.join(output_dir, "analysis", f"attention_from_pread_{spec.key}_{CONDITION}.csv")
    if not os.path.exists(p):
        src.missing.append(f"attention aggregate {os.path.basename(p)}")
        return None
    src.used["attention aggregate"] = p
    d = pd.read_csv(p)
    cols = [c for c in d.columns if c.startswith("to_")]
    return {**_curve(d, cols, 5), "n_turns": int(d["n_turns"].max()),
            "note": ("mean over heads and turns of the attention mass from p_read; block index = "
                     "hidden-state index; to_scaffold includes the BOS/prefix sink in this run")}


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generation_summary(gen: pd.DataFrame, p_star_resolved: Optional[set]) -> Dict[str, object]:
    from ..causal.positions import is_word_first

    wf = [is_word_first(t, w) for t, w in zip(gen["generated_text"], gen["generated_word"])]
    out = {"n_turns": int(len(gen)),
           "accuracy": T.rnd(gen["generated_correct"].astype(float).mean(), 4),
           "in_candidates": T.rnd(gen["generated_in_candidates"].astype(float).mean(), 4),
           "word_first": T.rnd(float(np.mean(wf)), 4),
           "note": "accuracy = generated word is one of the turn's targets, over all turns"}
    if p_star_resolved is not None:
        sub = gen[gen["row_id"].isin(p_star_resolved)]
        out["n_p_star_resolved"] = int(len(sub))
        out["accuracy_p_star_resolved"] = T.rnd(sub["generated_correct"].astype(float).mean(), 4)
    return out


# ---------------------------------------------------------------------------
# Per-model build
# ---------------------------------------------------------------------------


def load_metrics(path: str) -> pd.DataFrame:
    """Canonical-ordering candidate rows of the metrics parquet (hint rows
    dropped), the columns the geometry tier reads."""
    df = pd.read_parquet(path, columns=["row_id", "layer", "word", "word_type",
                                        "cosine_to_hint_mean", "rank_mean", "permutation_id"],
                         filters=[("permutation_id", "==", 0)])
    df = df[df["word_type"] != "hint"].drop(columns=["permutation_id"])
    df["word_type"] = df["word_type"].astype("category")
    return df.reset_index(drop=True)


def load_vectors(src: Sources, spec: ModelSpec, row_ids: Optional[set] = None):
    """Mean-pooled vectors of the 100-board subsample (``viz.loader``)."""
    from ..viz.loader import load_condition

    idx_p = src.get("vector subsample index", f"{spec.key}_vectors_subsample_index_{CONDITION}.csv")
    npz_p = src.get("vector subsample", f"{spec.key}_vectors_subsample_{CONDITION}_f16.npz")
    if not (idx_p and npz_p):
        return None
    cond = load_condition(os.path.dirname(npz_p), spec.key, CONDITION, pooling="mean")
    return cond


def board_projection(cond, row_id: int, candidates: Sequence[str], hint: str,
                     geo_cos: Optional[np.ndarray], spec: ModelSpec) -> Optional[Dict[str, object]]:
    idx = cond["index"]
    sel = idx[idx["row_id"] == row_id]
    if sel.empty:
        return None
    layers = list(range(spec.n_states))
    d = cond["vectors"].shape[1]
    H = np.full((len(layers), d), np.nan)
    C = np.full((len(layers), len(candidates), d), np.nan)
    ci = {w: i for i, w in enumerate(candidates)}
    for r in sel.itertuples():
        if int(r.layer) >= len(layers):
            continue
        v = cond["vectors"][r.Index]
        if r.word_type == "hint":
            H[int(r.layer)] = v
        elif r.word in ci:
            C[int(r.layer), ci[r.word]] = v
    keep = [i for i in range(len(candidates)) if np.isfinite(C[:, i, 0]).all()]
    if not np.isfinite(H[:, 0]).all() or len(keep) < 2:
        return None
    Ck = C[:, keep, :]
    cos_override = None if geo_cos is None else geo_cos[keep].T
    if cos_override is not None and not np.isfinite(cos_override).all():
        cos_override = None
    proj = T.hint_polar_projection(H, Ck, cos=cos_override)
    vec_cos = T.hint_polar_projection(H, Ck)["cos"]
    max_dev = (float(np.nanmax(np.abs(vec_cos - cos_override)))
               if cos_override is not None else None)
    xy = np.full((len(candidates), len(layers), 2), np.nan)
    xy[keep] = np.transpose(proj["xy"], (1, 0, 2))
    return {"method": "hint_polar_procrustes",
            "unit": "degrees",
            "xy": T.rnd_list(xy, 3),
            "explained_2d": T.rnd_list(proj["explained"], 4),
            "radius_source": "metrics" if cos_override is not None else "vectors",
            "max_abs_cos_dev_vectors_vs_metrics": T.rnd(max_dev, 5)}


def build_model(spec: ModelSpec, corpus: pd.DataFrame, output_dir: str, *, n_boot: int,
                n_boot_small: int, top_k: int, max_boards: Optional[int], log
                ) -> Dict[str, object]:
    """Everything the bundle holds for one model: aggregates, per-board
    documents (showcase turns), board-index columns, availability, checks."""
    src = Sources(output_dir, spec.key)
    notes: List[str] = []
    t_model = time.time()
    tokenizer = load_tokenizer(spec)
    prompt_fn = make_prompt_fn(corpus, tokenizer, spec)
    by = corpus.set_index("row_id")
    found: Dict[str, object] = {}        # values for the validation checks

    # --- generations -------------------------------------------------------
    gen_p = src.get("generations", f"{spec.key}_generation_{CONDITION}.csv")
    gen = pd.read_csv(gen_p).drop_duplicates("row_id").set_index("row_id") if gen_p else None

    # --- geometry ------------------------------------------------------------
    log(f"  [{spec.key}] geometry")
    met_p = src.get("metrics", f"{spec.key}_metrics_{CONDITION}.parquet")
    metrics = load_metrics(met_p) if met_p else None
    agg: Dict[str, object] = {"model": spec.key, "layers": list(range(spec.n_states))}
    if metrics is not None:
        geo = T.geometry_curves(metrics, n_boot=5000, seed=SEED)
        agg["geometry"] = {k: (T.rnd_list(v, 4) if k not in ("layer", "n") else v)
                           for k, v in geo.items()}
        found["geometry_top1"] = geo["top1"]
        found["geometry_margin"] = geo["margin"]
    mar_p = src.get("layer margins", f"{spec.key}_layer_margins_mean_{CONDITION}.csv")
    if mar_p and "geometry" in agg:
        m = pd.read_csv(mar_p).sort_values("layer")
        for c in ("adjusted_margin", "mean_anisotropy", "mean_margin"):
            agg["geometry"][f"csv_{c}"] = T.rnd_list(m[c], 4)
        found["csv_mean_margin"] = m["mean_margin"].tolist()
    conc_p = os.path.join(output_dir, "analysis", "analysis_concordance_by_layer.csv")
    if os.path.exists(conc_p) and "geometry" in agg:
        src.used["concordance by layer"] = conc_p
        cdf = pd.read_csv(conc_p)
        cdf = cdf[(cdf["model"] == spec.key) & (cdf["condition"] == CONDITION)
                  & (cdf["pooling"] == "mean")].sort_values("layer")
        agg["geometry"]["concordance"] = T.rnd_list(cdf["concordance"], 4)
        found["csv_concordance_top1"] = cdf["top1_accuracy"].tolist()
    agg["geometry_peaks"] = list(spec.peaks)

    # --- pairs (the causal stages' own) -----------------------------------
    rot = load_rotation(src)
    grids = load_grids(src)
    causal_ids = set()
    for df in rot.values():
        causal_ids |= set(int(v) for v in df["row_id"].unique())
    for grid, _ in grids.values():
        causal_ids |= set(int(v) for v in grid["row_id"].unique())
    pairs: Dict[int, Dict[str, object]] = {}
    draws_used = {}
    if causal_ids:
        for draw_name, draw in DRAWS.items():
            pt = reconstruct_pairs(output_dir, tokenizer, prompt_fn, draw)
            ids = set(int(v) for v in pt["row_id"])
            hit = causal_ids & ids
            if not hit:
                continue
            draws_used[draw_name] = {"sample_size": draw[0], "pilot_excluded": draw[1],
                                     "n_pairs": len(pt), "n_causal_turns": len(hit)}
            for r in pt.itertuples(index=False):
                if int(r.row_id) in hit:
                    pairs[int(r.row_id)] = {"donor_row_id": int(r.donor_row_id),
                                            "clean_target": str(r.clean_target),
                                            "donor_target": str(r.donor_target),
                                            "hint": str(r.hint), "donor_hint": str(r.donor_hint),
                                            "draw": draw_name}
        found["pairs_unmatched"] = len(causal_ids - set(pairs))
    agg["pairs"] = {"source": "rebuilt with causal.stages._Context's recipe (prompt-length "
                              "matched donors); the saved *_causal_pairs_*.csv is NOT what the "
                              "runs used", "draws": draws_used}

    # --- patching ------------------------------------------------------------
    if grids:
        log(f"  [{spec.key}] patching aggregates ({len(grids)} runs)")
        agg["patching"] = patching_aggregates(grids, spec, n_boot)
    else:
        notes.append(f"{spec.key}: no activation-patching grid")

    # --- rotation ------------------------------------------------------------
    if rot:
        log(f"  [{spec.key}] rotation aggregates ({', '.join(rot)})")
        agg["rotation"] = rotation_aggregates(rot, spec, output_dir, n_boot, n_boot_small, notes)
        # donor check: stored cosines vs the subsample's vectors
    else:
        notes.append(f"{spec.key}: no rotation runs")

    # --- attention -------------------------------------------------------------
    att = attention_aggregate(src, output_dir, spec)
    if att:
        agg["attention"] = att
        found["attention"] = att
    att_turn_p = src.get("attention per turn", f"{spec.key}_lens_attention_pread_{CONDITION}.csv")

    # --- lens aggregates -------------------------------------------------------
    agg["lens"] = lens_aggregates(src, output_dir, spec)
    found["lens_csv"] = agg["lens"].get("answer")

    # --- showcase set ----------------------------------------------------------
    vidx_p = src.path(f"{spec.key}_vectors_subsample_index_{CONDITION}.csv")
    vnpz_p = src.path(f"{spec.key}_vectors_subsample_{CONDITION}_f16.npz")
    vec_ids = (set(int(v) for v in pd.read_csv(vidx_p, usecols=["row_id"])["row_id"].unique())
               if os.path.exists(vidx_p) and os.path.exists(vnpz_p) else set())
    showcase = sorted(causal_ids | vec_ids)
    if max_boards is not None:
        showcase = sorted(vec_ids)[: max_boards // 2] + sorted(causal_ids)[: max_boards // 2]
        showcase = sorted(set(showcase))
    show_set = set(showcase)

    # --- lens per turn -----------------------------------------------------------
    log(f"  [{spec.key}] lens per turn")
    lens = lens_per_turn(src, spec, corpus, tokenizer, showcase, top_k, log)
    if lens is not None:
        found["lens_recomputed"] = lens_curves_from_scores(lens, corpus, spec)
        found["lens_vs_apply"] = lens_check_against_apply(lens, corpus, tokenizer)
        lens_ids = set(lens["row_ids"])
        lens.pop("_check", None)
        gc.collect()
    else:
        notes.append(f"{spec.key}: per-turn lens not computed (answer-position dump missing)")
        lens_ids = set()

    # --- generation --------------------------------------------------------------
    p_star_ids = None
    ans_idx_p = src.path(f"{spec.key}_lens_answer_index_{CONDITION}.csv")
    if os.path.exists(ans_idx_p):
        ai = pd.read_csv(ans_idx_p)
        p_star_ids = set(int(v) for v in ai.loc[~ai["p_star_missing"].astype(bool), "row_id"])
    if gen is not None:
        agg["generation"] = generation_summary(gen.reset_index(), p_star_ids)
        found["generation"] = agg["generation"]

    # --- per-board documents -------------------------------------------------------
    vec = load_vectors(src, spec) if vec_ids else None
    if vec is None:
        notes.append(f"{spec.key}: no vector subsample (no 2-D projection)")
    log(f"  [{spec.key}] {len(showcase)} board documents")
    met_by = ({int(k): g for k, g in metrics[metrics["row_id"].isin(show_set)].groupby("row_id")}
              if metrics is not None else {})
    att_by = {}
    if att_turn_p:
        a = pd.read_csv(att_turn_p)
        a = a[a["row_id"].isin(show_set)]
        att_by = {int(k): g.sort_values("layer") for k, g in a.groupby("row_id")}
    rot_show = {k: v[v["row_id"].isin(show_set)] for k, v in rot.items()}
    grid_show = {k: (g[g["row_id"].isin(show_set)], n[n["row_id"].isin(show_set)])
                 for k, (g, n) in grids.items()}
    boards: Dict[int, Dict[str, object]] = {}
    pread_mismatch = 0
    donor_dev: List[float] = []
    proj_dev: List[float] = []
    for rid in showcase:
        row = by.loc[rid]
        cands = list(row["candidates"])
        targets, black = list(row["targets"]), list(row["black"])
        wt = ["target" if w in targets else "black" if w in black else "tan" for w in cands]
        doc: Dict[str, object] = {"schema": SCHEMA_VERSION, "model": spec.key, "row_id": int(rid),
                                  "hint": str(row["output"]), "candidates": cands,
                                  "word_type": wt, "targets": targets,
                                  "layers": list(range(spec.n_states))}
        g = gen.loc[rid] if gen is not None and rid in gen.index else None
        if g is not None:
            doc["answer"] = {"generated_text": g["generated_text"] if isinstance(g["generated_text"], str) else None,
                             "generated_word": g["generated_word"] if isinstance(g["generated_word"], str) else None,
                             "correct": bool(g["generated_correct"]),
                             "in_candidates": bool(g["generated_in_candidates"])}
        pair = pairs.get(rid)
        doc["pair"] = pair
        # geometry
        geo_cos = None
        if rid in met_by:
            bg = T.board_geometry(met_by[rid], cands, targets, doc["layers"])
            geo_cos = bg["cos"]
            doc["geometry"] = {"cos": T.rnd_list(bg["cos"], 4),
                               "rank": [[None if not np.isfinite(v) else int(v) for v in r]
                                        for r in bg["rank"]],
                               "target_best_rank": [None if not np.isfinite(v) else int(v)
                                                    for v in bg["target_best_rank"]],
                               "top1_word": bg["top1_word"]}
        # projection
        if vec is not None and rid in vec_ids:
            pj = board_projection(vec, rid, cands, doc["hint"], geo_cos, spec)
            if pj:
                doc["projection"] = pj
                if pj["max_abs_cos_dev_vectors_vs_metrics"] is not None:
                    proj_dev.append(pj["max_abs_cos_dev_vectors_vs_metrics"])
            # donor identity check against the rotation's stored cosines
            if pair and "sweep" in rot_show:
                sw = rot_show["sweep"]
                sw = sw[(sw["row_id"] == rid) & (sw["arm"] == "equalise")]
                sel = vec["index"][vec["index"]["row_id"] == rid]
                for r in sw.itertuples():
                    s2 = sel[sel["layer"] == r.layer]
                    hv = s2[s2["word_type"] == "hint"]
                    dv = s2[s2["word"] == pair["donor_target"]]
                    if hv.empty or dv.empty:
                        continue
                    a_, b_ = vec["vectors"][hv.index[0]], vec["vectors"][dv.index[0]]
                    c_ = float(a_ @ b_ / np.linalg.norm(a_) / np.linalg.norm(b_))
                    donor_dev.append(abs(c_ - r.cos_donor_before))
        # tokens
        gtext = g["generated_text"] if g is not None else None
        gword = g["generated_word"] if g is not None else None
        prompt = prompt_fn(rid, row["output"])
        suffix, p_star = T.measurement(tokenizer, prompt, gtext, gword)
        tok = T.token_role_map(tokenizer, prompt, suffix, p_star, hint=str(row["output"]),
                               candidates=cands,
                               clean_target=pair["clean_target"] if pair else targets[0],
                               donor_target=pair["donor_target"] if pair else None)
        doc["tokens"] = tok
        # lens
        if lens is not None and rid in lens_ids:
            if lens["p_read"][rid] != tok["p_read"]:
                pread_mismatch += 1
            lz = {"p_star": int(lens["p_star"][rid]), "p_read": int(lens["p_read"][rid])}
            for name in ("raw", "tuned"):
                if name not in lens:
                    continue
                sc = lens[name][rid]
                rk = np.stack([T.ranks_from_scores(sc[:, l]) for l in range(sc.shape[1])], axis=1)
                t_idx = [i for i, w in enumerate(cands) if w in set(targets)]
                lz[name] = {"score": T.rnd_list(sc, 3),
                            "rank": rk.tolist(),
                            "target_best_rank": [int(min(rk[i, l] for i in t_idx if rk[i, l] > 0))
                                                 if any(rk[i, l] > 0 for i in t_idx) else None
                                                 for l in range(sc.shape[1])],
                            "top_tokens": lens.get(f"{name}_top", {}).get(rid)}
            doc["lens"] = lz
        # patching
        pb = patching_board(grid_show, rid) if grids else None
        if pb:
            doc["patching"] = pb
        rb = rotation_board(rot_show, rid) if rot else None
        if rb:
            doc["rotation"] = rb
        if rid in att_by:
            ga = att_by[rid]
            doc["attention"] = {"layer": [int(v) for v in ga["layer"]],
                                **{c: T.rnd_list(ga[c], 5) for c in ga.columns if c.startswith("to_")}}
        boards[rid] = doc
    found["pread_mismatch"] = pread_mismatch
    found["donor_cos_dev"] = donor_dev
    found["projection_cos_dev"] = proj_dev

    # --- board-index columns ---------------------------------------------------------
    index_cols: Dict[int, Dict[str, object]] = {}
    rank_at = {}
    if metrics is not None:
        key_layers = sorted(set(spec.peaks) | {spec.n_layers})
        sub = metrics[metrics["layer"].isin(key_layers) & (metrics["word_type"] == "target")]
        best = sub.groupby(["row_id", "layer"])["rank_mean"].min().unstack()
        rank_at = {int(r): {str(int(l)): (None if not np.isfinite(v) else int(v))
                            for l, v in best.loc[r].items()} for r in best.index}
    patched = set()
    for grid, _ in grids.values():
        patched |= set(int(v) for v in grid["row_id"].unique())
    rot_runs = {k: set(int(v) for v in df["row_id"].unique()) for k, df in rot.items()}
    att_ids = set(att_by) if att_by else set()
    if att_turn_p:
        att_ids = set(int(v) for v in pd.read_csv(att_turn_p, usecols=["row_id"])["row_id"].unique())
    for rid in corpus["row_id"].astype(int):
        g = gen.loc[rid] if gen is not None and rid in gen.index else None
        index_cols[rid] = {
            "answer": (g["generated_word"] if g is not None and isinstance(g["generated_word"], str)
                       else None),
            "correct": bool(g["generated_correct"]) if g is not None else None,
            "rank_at": rank_at.get(rid),
            "has": {"board_file": rid in boards, "vectors": rid in vec_ids,
                    "lens": rid in lens_ids, "patching": rid in patched,
                    "rotation": sorted(k for k, ids in rot_runs.items() if rid in ids),
                    "attention": rid in att_ids},
        }

    avail = {
        "geometry": metrics is not None,
        "projection": bool(vec_ids),
        "lens_aggregate": "answer" in agg["lens"],
        "lens_per_turn": lens is not None,
        "lens_tuned_per_turn": lens is not None and "tuned" in lens,
        "lens_top_tokens": bool(lens is not None and top_k),
        "patching_denoise": "denoise" in agg.get("patching", {}),
        "patching_noise": "noise" in agg.get("patching", {}),
        "rotation": sorted(rot),
        "attention": att is not None,
        "generation": gen is not None,
    }
    del metrics, lens, vec
    gc.collect()
    return {"spec": spec, "aggregates": agg, "boards": boards, "index": index_cols,
            "available": avail, "sources": src, "notes": notes, "found": found,
            "seconds": time.time() - t_model}
