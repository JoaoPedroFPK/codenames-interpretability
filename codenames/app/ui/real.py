"""The real bundle (``codenames.app.store``) mapped onto the UI's view model.

Same four functions as ``mock`` and the same shapes (documented in ``data``).
Nothing here computes a result: values are the bundle's, re-keyed and
re-oriented (candidate-major arrays to layer-major, fractions to percent where
the view model says percent). The few derived values are labelled where they
are produced.
"""

from __future__ import annotations

import functools
from typing import Dict, List, Optional

import numpy as np

from codenames.app import store

SHORT = {"mistral": "Mistral", "qwen": "Qwen", "llama": "Llama"}
# The paper's human baseline (Codenames Duet guessers on the same turns); a
# corpus fact quoted in the text, not a quantity of the bundle.
HUMAN_ACCURACY = 0.697
OFFSETS = ["l+1", "l+2", "l+4", "final"]
ARMS = ("equalise", "displacement", "swap", "hold_target")


def _f(v):
    """JSON number or None (NaN never reaches a figure)."""
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _fl(xs) -> List[Optional[float]]:
    return [_f(v) for v in xs] if xs is not None else None


def _pct(xs):
    return None if xs is None else [None if v is None else 100.0 * v for v in _fl(xs)]


def _align(layers_out, layers_in, values):
    """Values keyed by ``layers_in`` placed on ``layers_out`` (None where absent)."""
    pos = {int(l): i for i, l in enumerate(layers_in)}
    return [values[pos[l]] if l in pos else None for l in layers_out]


def _T(m):
    """Candidate-major [cand][layer] to layer-major [layer][cand]."""
    return [list(r) for r in zip(*m)] if m else []


# ------------------------------------------------------------------ manifest

def _trough(geo: Optional[dict], peaks) -> Optional[int]:
    if not geo or not geo.get("top1"):
        return None
    p1, p2 = peaks
    seg = [(v, l) for l, v in enumerate(geo["top1"]) if p1 < l < p2 and v is not None]
    return min(seg)[1] if seg else None


def _pending(key: str, info: dict, agg: dict) -> List[str]:
    out = []
    av = info.get("available", {})
    rot = agg.get("rotation") or {}
    if not (av.get("patching_denoise") or av.get("patching_noise")):
        out.append(f"{SHORT.get(key, key)} was not patched (no activation-patching grid in output/).")
    if not av.get("rotation"):
        out.append(f"{SHORT.get(key, key)} was not rotated (no rotation run in output/).")
    cum = rot.get("cum")
    if cum is not None and not cum.get("displacement_control_valid", True):
        why = (cum.get("displacement_control_note") or "").split(";")[0]
        out.append("Cumulative rotation: this run's displacement control is not distance-matched"
                   + (f" ({why})" if why else "") + "; the matched-control rerun is pending.")
    if rot.get("sweep") and not rot.get("overwrite"):
        out.append("The overwrite reference (all candidate spans reverse-patched) is quoted in the paper but "
                   "not in this bundle.")
    return out


@functools.lru_cache(maxsize=1)
def manifest() -> dict:
    man = store.manifest()
    models, samples = [], {"patching": {}, "rotation": {}, "lens": {}, "vectors": None}
    for key, info in man["models"].items():
        agg = store.aggregates(key)
        av = info.get("available", {})
        rot = agg.get("rotation") or {}
        pat = agg.get("patching") or {}
        methods = dict(
            geometry=bool(av.get("geometry")), vectors=bool(av.get("projection")),
            lens=bool(av.get("lens_per_turn") or av.get("lens_aggregate")),
            patching=bool(av.get("patching_denoise") or av.get("patching_noise")),
            rotation="sweep" in (av.get("rotation") or []),
            cumulative="cum" in (av.get("rotation") or []),
            persistence="persist" in (av.get("rotation") or []),
            attention=bool(av.get("attention")),
        )
        if pat:
            samples["patching"][key] = (pat.get("denoise") or pat.get("noise"))["n_turns"]
        if rot.get("sweep"):
            samples["rotation"][key] = rot["sweep"]["n_turns"]
        raw = ((agg.get("lens") or {}).get("answer") or {}).get("raw")
        if raw and raw.get("n"):
            samples["lens"][key] = int(max(v for v in raw["n"] if v is not None))
        peaks = list(info["peaks"])
        models.append(dict(key=key, label=info["label"], short=SHORT.get(key, key),
                           n_layers=int(info["n_layers"]), peaks=peaks,
                           trough=_trough(agg.get("geometry"), peaks), methods=methods,
                           pending=_pending(key, info, agg), notes=list(info.get("notes", [])),
                           n_board_files=int(info.get("n_board_files", 0))))
    idx = store.board_index()
    n_vec = {k: sum(1 for t in idx["turns"] if t["models"].get(k, {}).get("has", {}).get("vectors"))
             for k in man["models"]}
    samples["vectors"] = max(n_vec.values()) if n_vec else None
    return dict(n_turns=int(idx["n_turns"]), models=models, samples=samples,
                built=man.get("built"), validation={k: man["validation"][k]
                                                    for k in ("n_checks", "n_pass", "n_fail", "n_skipped")})


# ------------------------------------------------------------------ aggregates

def _lens_curve(c: Optional[dict], layers) -> Optional[dict]:
    if not c:
        return None
    return dict(top1=_align(layers, c["layer"], _fl(c["top1"])),
                lo=_align(layers, c["layer"], _fl(c.get("ci_lo"))) if c.get("ci_lo") else None,
                hi=_align(layers, c["layer"], _fl(c.get("ci_hi"))) if c.get("ci_hi") else None)


def _emergence(top1) -> Optional[int]:
    """First layer at which the curve reaches 90% of its final value (the
    marker the patching figures label "lens at 90% of final")."""
    vals = [v for v in top1 if v is not None]
    if not vals:
        return None
    final = vals[-1]
    for l, v in enumerate(top1):
        if v is not None and v >= 0.9 * final:
            return l
    return None


def _lens(ln: dict, layers) -> Optional[dict]:
    ans = ln.get("answer") or {}
    if not ans:
        return None
    out = {k: _lens_curve(ans.get(k), layers) for k in ("raw", "tuned")}
    ri = (ln.get("random_init") or {}).get("raw")
    out["random_init"] = _align(layers, ri["layer"], _fl(ri["top1"])) if ri else None
    sh = (ln.get("shuffle") or {}).get("raw")
    out["shuffle_p975"] = _align(layers, sh["layer"], _fl(sh["top1_p97_5"])) if sh else None
    out["emergence"] = {k: _emergence(v["top1"]) for k, v in out.items()
                        if k in ("raw", "tuned") and v}
    return out


def _patching(pat: dict) -> Optional[dict]:
    if not pat:
        return None
    out = {"null": {}, "perm_threshold": {}, "n": None, "fdr": {}, "beats_null": {}}
    for d in ("denoise", "noise"):
        blk = pat.get(d)
        if not blk:
            out[d] = {}
            continue
        out["n"] = out["n"] or blk["n_turns"]
        out[d] = {r: dict(mean=_fl(v["mean"]), lo=_fl(v["lo"]), hi=_fl(v["hi"]), run=v.get("run"),
                          null_matched=_fl(v.get("null_matched")))
                  for r, v in blk["roles"].items()}
        out["fdr"][d] = {r: v.get("survives_fdr") for r, v in blk["roles"].items()}
        out["beats_null"][d] = {r: v.get("beats_null") for r, v in blk["roles"].items()}
        pooled = blk.get("null_pooled") or {}
        run = "base" if "base" in pooled else next(iter(pooled), None)
        out["null"][d] = _fl(pooled[run]) if run else None
        perm = blk.get("perm_threshold") or {}
        out["perm_threshold"][d] = _f(perm.get("base", next(iter(perm.values()), None)))
    return out


def _rotation(rot: dict, layers, peaks, pat: Optional[dict]) -> Optional[dict]:
    sw = rot.get("sweep")
    if not sw:
        return None
    cells = sw["cells"].get("1") or {}
    sweep = {a: dict(mean=_align(layers, c["layer"], _pct(c["e"])),
                     lo=_align(layers, c["layer"], _pct(c["lo"])),
                     hi=_align(layers, c["layer"], _pct(c["hi"])))
             for a, c in cells.items()}
    out = dict(sweep=sweep, n=sw["n_turns"], dose=None, cumulative=None, persistence=None, overwrite=None,
               ld_clean_mean=_f(sw.get("ld_clean_mean")), ld_corrupt_mean=_f(sw.get("ld_corrupt_mean")))
    ds = rot.get("dose")
    if ds:
        dose: Dict[str, dict] = {}
        for akey in sorted(ds["cells"], key=float):
            if float(akey) == 0:
                continue      # alpha 0 is the identity check
            c = ds["cells"][akey].get("equalise")
            if not c:
                continue
            for l, e, lo, hi in zip(c["layer"], c["e"], c["lo"], c["hi"]):
                rec = dose.setdefault(str(int(l)), dict(alpha=[], mean=[], lo=[], hi=[]))
                rec["alpha"].append(float(akey))
                for k, v in (("mean", e), ("lo", lo), ("hi", hi)):
                    rec[k].append(None if _f(v) is None else 100 * _f(v))
        out["dose"] = dose or None
    cm = rot.get("cum")
    if cm:
        cc = cm["cells"].get("1") or {}
        starts = sorted({int(l) for c in cc.values() for l in c["layer"]})
        valid = bool(cm.get("displacement_control_valid", False))
        arms = {}
        for a in ARMS:
            c = cc.get(a)
            if not c or (a == "displacement" and not valid):
                arms[a] = dict(mean=[None] * len(starts), lo=[None] * len(starts), hi=[None] * len(starts))
                continue
            arms[a] = {k: _align(starts, c["layer"], _pct(c[src]))
                       for k, src in (("mean", "e"), ("lo", "lo"), ("hi", "hi"))}
        single = {a: [sweep[a]["mean"][s] if a in sweep and s < len(layers) else None for s in starts]
                  for a in ARMS}
        out["cumulative"] = dict(start=starts, valid_control=valid, arms=arms, single=single,
                                 note=cm.get("displacement_control_note"), n=cm["n_turns"])
    ps = rot.get("persist")
    if ps and ps.get("persistence"):
        pers = {}
        for r in ps["persistence"]:
            if r["arm"] != "equalise" or abs(r["alpha"] - 1.0) > 1e-9:
                continue
            share = [None if (_f(a) is None or not _f(c)) else _f(a) / _f(c)
                     for a, c in zip(r["spread"], r["spread_clean"])]
            pers[str(r["layer"])] = dict(offsets=OFFSETS, layers=[None if v is None else int(v)
                                                                  for v in r["horizon_layer"]],
                                         share=share, n=r["n"])
        out["persistence"] = pers or None
    # The paper's overwrite reference (all candidate spans reverse-patched), already on the
    # rotation's ratio-of-sums scale in percent (bundle.overwrite_reference).
    ow = rot.get("overwrite")
    out["overwrite"] = (dict(layers=ow["layers"], cand_all=ow["cand_all"], lo=ow["lo"], hi=ow["hi"])
                        if ow else None)
    return out


def _attention(att: Optional[dict], layers) -> Optional[dict]:
    if not att:
        return None
    return {k: _align(layers, att["layer"], _fl(v)) for k, v in att.items() if k.startswith("to_")}


@functools.lru_cache(maxsize=8)
def aggregates(model: str) -> dict:
    a = store.aggregates(model)
    info = store.model_info(model)
    layers = list(range(int(info["n_states"])))
    out = dict(model=model, layers=layers)
    g = a.get("geometry")
    out["geometry"] = (dict(top1=_align(layers, g["layer"], _fl(g["top1"])),
                            lo=_align(layers, g["layer"], _fl(g["top1_lo"])),
                            hi=_align(layers, g["layer"], _fl(g["top1_hi"])),
                            # the paper's standardised margin (App. "Standardised margin")
                            margin=(_align(layers, g["layer"], _fl(g["csv_adjusted_margin"]))
                                    if g.get("csv_adjusted_margin") else None),
                            random_init=None)
                       if g else None)
    gen = a.get("generation") or {}
    out["generation"] = dict(accuracy=_f(gen.get("accuracy")), parseable=_f(gen.get("in_candidates")),
                             human=HUMAN_ACCURACY)
    out["lens"] = _lens(a.get("lens") or {}, layers)
    out["patching"] = _patching(a.get("patching"))
    out["attention"] = _attention(a.get("attention"), layers)
    out["rotation"] = _rotation(a.get("rotation") or {}, layers, info["peaks"], out["patching"])
    return out


# ------------------------------------------------------------------ board index

@functools.lru_cache(maxsize=1)
def board_index() -> List[dict]:
    rows = []
    for t in store.board_index()["turns"]:
        models = {}
        for m, r in t["models"].items():
            h = r.get("has") or {}
            models[m] = dict(answer=r.get("answer"), correct=r.get("correct"),
                             has=dict(board=bool(h.get("board_file")), geometry=bool(h.get("board_file")),
                                      vectors=bool(h.get("vectors")), lens=bool(h.get("lens")),
                                      patching=bool(h.get("patching")),
                                      rotation="sweep" in (h.get("rotation") or []),
                                      attention=bool(h.get("attention"))))
        rows.append(dict(row_id=int(t["row_id"]), hint=t["hint"], targets=list(t["targets"]),
                         candidates=list(t["candidates"]), n_candidates=len(t["candidates"]),
                         models=models))
    return rows


# ------------------------------------------------------------------ board

def _prompt(tok: dict) -> Optional[dict]:
    """Token texts with one display role each: the grid's base role, with the
    derived single-position roles (p_read, the scaffold before it) laid over."""
    if not tok or not tok.get("text"):
        return None
    roles = list(tok["role"])
    der = tok.get("derived") or {}
    for p in der.get("scaffold", []):
        if 0 <= p < len(roles):
            roles[p] = "scaffold"
    p_read = tok.get("p_read")
    if p_read is not None and 0 <= p_read < len(roles):
        roles[p_read] = "p_read"
    n_prompt = tok.get("n_prompt", len(roles))
    seq = [dict(t=t, role=r) for t, r in zip(tok["text"], roles)]
    return dict(clean=seq, corrupt=None, p_read=p_read, n_prompt=n_prompt,
                p_read_resolved=tok.get("p_read_resolved"))


def _rows(block) -> List[dict]:
    """A per-board rotation block as rows with an ``arm`` key. The bundle
    stores ``{arm: {column: [values]}}``; a list of row dicts is taken as is."""
    if not block:
        return []
    if isinstance(block, list):
        return block
    rows = []
    for arm, cols in block.items():
        n = len(cols.get("layer", []))
        for i in range(n):
            rows.append({"arm": arm, **{k: v[i] for k, v in cols.items() if isinstance(v, list) and len(v) == n}})
    return rows


def _rotation_board(rot: dict, layers, agg_rot: Optional[dict]) -> Optional[dict]:
    sw = rot.get("sweep")
    if not sw or "equalise" not in sw:
        return None
    eq = sw["equalise"]
    arms = {}
    for a, rec in sw.items():
        arms[a] = dict(ld=_align(layers, rec["layer"], _fl(rec["ld_intervened"])),
                       cos_target_after=_align(layers, rec["layer"], _fl(rec["cos_target_after"])),
                       cos_donor_after=_align(layers, rec["layer"], _fl(rec["cos_donor_after"])))
    out = dict(ld_clean=_f(rot["ld_clean"]), ld_corrupt=_f(rot["ld_corrupt"]), arms=arms,
               cos_target_before=_align(layers, eq["layer"], _fl(eq["cos_target_before"])),
               cos_donor_before=_align(layers, eq["layer"], _fl(eq["cos_donor_before"])),
               cos_pool_mean=_align(layers, eq["layer"], _fl(eq["cos_pool_mean_before"])),
               dose=None, cumulative=None, persistence=None)
    dose: Dict[str, dict] = {}
    for r in _rows(rot.get("dose")):
        if r["arm"] != "equalise" or r["alpha"] == 0:
            continue
        d = dose.setdefault(str(r["layer"]), dict(alpha=[], ld=[]))
        d["alpha"].append(r["alpha"])
        d["ld"].append(_f(r["ld_intervened"]))
    out["dose"] = dose or None
    cum_rows = [r for r in _rows(rot.get("cum")) if abs(r["alpha"] - 1.0) < 1e-9]
    if cum_rows:
        starts = sorted({r["layer"] for r in cum_rows})
        valid = bool(((agg_rot or {}).get("cumulative") or {}).get("valid_control", False))
        arms_c = {}
        for a in ARMS:
            by = {r["layer"]: _f(r["ld_intervened"]) for r in cum_rows if r["arm"] == a}
            arms_c[a] = None if (a == "displacement" and not valid) or not by else [by.get(s) for s in starts]
        out["cumulative"] = dict(start=starts, valid_control=valid, arms=arms_c)
    pers = {}
    for r in _rows(rot.get("persist")):
        if r["arm"] != "equalise" or abs(r["alpha"] - 1.0) > 1e-9:
            continue
        sp = [_f(r.get(f"cos_spread_{h}")) for h in ("p1", "p2", "p4", "final")]
        sc = [_f(r.get(f"cos_spread_{h}_clean")) for h in ("p1", "p2", "p4", "final")]
        if all(v is None for v in sp):
            continue
        hl = [r.get(f"persist_{h}_layer") for h in ("p1", "p2", "p4", "final")]
        pers[str(r["layer"])] = dict(offsets=OFFSETS, layers=[None if v is None else int(v) for v in hl],
                                     spread=sp, spread_clean=sc)
    out["persistence"] = pers or None
    return out


def board(model: str, row_id: int) -> dict:
    """Raises KeyError when the turn has no board document for ``model``."""
    d = store.board(model, int(row_id))
    if d is None:
        raise KeyError(row_id)
    info = store.model_info(model)
    layers = list(range(int(info["n_states"])))
    cands = list(d["candidates"])
    ans = d.get("answer") or {}
    pair = d.get("pair")
    out = dict(row_id=int(d["row_id"]), model=model, hint=d["hint"], targets=list(d["targets"]),
               candidates=cands, word_type=d.get("word_type"),
               answer=ans.get("generated_word"), correct=ans.get("correct"),
               generated_text=ans.get("generated_text"), n_layers=int(info["n_layers"]),
               donor=(dict(row_id=pair["donor_row_id"], hint=pair["donor_hint"], target=pair["donor_target"])
                      if pair else None),
               cosine=None, projection=None, lens=None, patching=None, rotation=None, attention=None,
               prompt=_prompt(d.get("tokens")))
    geo = d.get("geometry")
    if geo:
        out["cosine"] = [[_f(v) for v in row] for row in _T(geo["cos"])]
    pj = d.get("projection")
    if pj and pj.get("xy"):
        per_layer = _T(pj["xy"])     # [layer][cand][2]
        out["projection"] = dict(
            points=[[[0.0, 0.0]] + [[_f(p[0]), _f(p[1])] if p else [None, None] for p in row]
                    for row in per_layer],
            method=pj.get("method"), unit=pj.get("unit", "degrees"),
            explained=_fl(pj.get("explained_2d")))
    lz = d.get("lens")
    if lz:
        out["lens"] = {k: [[_f(v) for v in row] for row in _T(lz[k]["score"])]
                       for k in ("raw", "tuned") if lz.get(k)}
        out["lens_top_tokens"] = {k: lz[k].get("top_tokens") for k in ("raw", "tuned") if lz.get(k)}
        out["lens_p_read"] = lz.get("p_read")
    pb = d.get("patching")
    rot = d.get("rotation")
    if pb:
        roles = [r for r in pb.get("denoise", {})] or [r for r in pb.get("noise", {})]
        out["patching"] = dict(
            ld_clean=_f(rot["ld_clean"]) if rot else None,
            ld_corrupt=_f(rot["ld_corrupt"]) if rot else None,
            ld_source="rotation run (same pair, same p_read)" if rot else None,
            denoise={r: _align(layers, layers[:len(v)], _fl(v)) for r, v in pb.get("denoise", {}).items()},
            noise={r: _align(layers, layers[:len(v)], _fl(v)) for r, v in pb.get("noise", {}).items()},
            roles=roles, n_positions=pb.get("n_positions"))
    if rot:
        out["rotation"] = _rotation_board(rot, layers, aggregates(model).get("rotation"))
    att = d.get("attention")
    if att:
        out["attention"] = _attention(att, layers)
    return out
