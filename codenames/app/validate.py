"""Checks the bundle against the paper's numbers ledger (``icml2027/NUMBERS.md``).

Every expected value below is copied from the ledger (section named in the
check) at the precision the ledger prints; the tolerance is half a unit of
that last digit unless stated. Internal-consistency checks (recomputed
per-turn quantities against the aggregate CSVs) use tight tolerances. The
build writes all results to ``manifest.json`` and exits non-zero if any check
fails; a check whose inputs are absent (e.g. a model without a patching grid)
is reported as ``skipped``, never as passed.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np

H3 = 0.0005 + 1e-9      # half a unit of the 3rd decimal
H2 = 0.005 + 1e-9
H4 = 0.00005 + 1e-9


def _at(curve: Dict, key: str, layer: int):
    layers = curve.get("layer") or curve.get("layers")
    return curve[key][list(layers).index(layer)]


def _rot(agg, kind, arm, layer, alpha="1", key="e"):
    cells = agg["rotation"][kind]["cells"][alpha][arm]
    return cells[key][cells["layer"].index(layer)]


def _patch(agg, direction, role, layer, key="mean"):
    return agg["patching"][direction]["roles"][role][key][layer]


def _persist(agg, kind, layer, arm, key, h):
    rows = agg["rotation"][kind]["persistence"]
    r = next(x for x in rows if x["layer"] == layer and x["arm"] == arm)
    return r[key][r["horizon"].index(h)]


def expected_checks() -> List[tuple]:
    """``(model, name, expected, tol, getter)``; ``getter(agg, found)``."""
    C: List[tuple] = []

    def add(model, name, expected, tol, getter):
        C.append((model, name, expected, tol, getter))

    # Geometry tier (depth): cosine top-1 by layer
    geo = {"mistral": {5: .525, 12: .183, 23: .503, 32: .221},
           "qwen": {9: .505, 16: .229, 22: .513, 28: .141},
           "llama": {5: .532, 12: .180, 22: .562, 32: .198}}
    for m, d in geo.items():
        for layer, v in d.items():
            add(m, f"geometry cosine top-1 L{layer}", v, H3,
                lambda a, f, L=layer: a["geometry"]["top1"][L])
        add(m, "geometry top-1 equals analysis_concordance_by_layer.csv (max |diff|)", 0.0, 1e-9,
            lambda a, f: float(np.max(np.abs(np.array(f["geometry_top1"])
                                              - np.array(f["csv_concordance_top1"])))))
        add(m, "geometry margin equals *_layer_margins_mean_*.csv mean_margin (max |diff|)", 0.0, 1e-6,
            lambda a, f: float(np.max(np.abs(np.array(f["geometry_margin"])
                                              - np.array(f["csv_mean_margin"])))))
    peaks = {"mistral": (5, 23, 32), "qwen": (9, 22, 28), "llama": (5, 22, 32)}
    for m, (p1, p2, last) in peaks.items():
        half = last // 2
        add(m, f"first peak = argmax top-1 over L0-{half}", p1, 0,
            lambda a, f, h=half: int(np.argmax(a["geometry"]["top1"][:h + 1])))
        add(m, f"second peak = argmax top-1 over L{half + 1}-{last}", p2, 0,
            lambda a, f, h=half: int(h + 1 + np.argmax(a["geometry"]["top1"][h + 1:])))
    # Peak separation margin (thesis Table 6.2 / Llama T6)
    for m, layer, v, tol in (("mistral", 5, .083, H3), ("qwen", 10, .095, H3),
                             ("llama", 5, .0908, H4)):
        add(m, f"raw margin L{layer} (peak)", v, tol, lambda a, f, L=layer: a["geometry"]["margin"][L])
    for m, layer, v in (("mistral", 32, .0275), ("qwen", 28, .0346), ("llama", 32, .0364)):
        add(m, f"raw margin final L{layer}", v, H4, lambda a, f, L=layer: a["geometry"]["margin"][L])

    # Generation
    for m, v in (("mistral", .617), ("qwen", .595), ("llama", .640)):
        add(m, "generation accuracy (all 7,703 turns)", v, H3,
            lambda a, f: a["generation"]["accuracy"])
    for m, v in (("mistral", .704), ("qwen", .650), ("llama", .666)):
        add(m, "generation accuracy on p*-resolved turns", v, H3,
            lambda a, f: a["generation"]["accuracy_p_star_resolved"])
    for m, n in (("mistral", 6752), ("qwen", 7051), ("llama", 7407)):
        add(m, "turns with resolved p*", n, 0, lambda a, f: a["generation"]["n_p_star_resolved"])

    # Lens tier (answer channel, p_read)
    # the ledger prints the final-layer Mistral value truncated (.700; CSV 0.70083), and
    # gives Qwen's final layer as 0.648 (calibration) and 0.649 (curve list); the CSV is 0.64799
    lens = {"mistral": [("raw", 22, .709), ("raw", 32, .7005), ("raw", 5, .075), ("tuned", 20, .615)],
            "qwen": [("raw", 24, .577), ("raw", 28, .648), ("raw", 22, .178), ("tuned", 23, .378)],
            "llama": [("raw", 22, .506), ("raw", 32, .666), ("raw", 18, .256), ("tuned", 18, .390)]}
    for m, items in lens.items():
        for lname, layer, v in items:
            add(m, f"lens {lname} top-1 L{layer}", v, H3,
                lambda a, f, ln=lname, L=layer: _at(a["lens"]["answer"][ln], "top1", L))
        for lname in ("raw", "tuned"):
            # curves are stored at 4 decimals; allow at most one turn per layer to fall the
            # other way on a float32 near-tie (one turn = 1/6752 .. 1/7407)
            add(m, f"per-turn lens {lname} recomputed = lens_curves CSV (max |diff| top-1)",
                0.0, 1.0 / 6752 + H4,
                lambda a, f, ln=lname: float(np.max(np.abs(
                    np.array(f["lens_recomputed"][ln])
                    - np.array(a["lens"]["answer"][ln]["top1"], dtype=float)))) if f.get("lens_recomputed") else None)
            add(m, f"vectorised lens {lname} = lens.apply.compute_scores (max |score diff|, 40 turns)",
                0.0, 1e-3, lambda a, f, ln=lname: f["lens_vs_apply"][ln]["max_abs_score_diff"]
                if f.get("lens_vs_apply") else None)
            add(m, f"vectorised lens {lname} ranks = compute_scores ranks (mismatches)", 0, 0,
                lambda a, f, ln=lname: f["lens_vs_apply"][ln]["rank_mismatches"]
                if f.get("lens_vs_apply") else None)
        add(m, "p_read from token map = lens answer index p_read (mismatching showcase turns)", 0, 0,
            lambda a, f: f.get("pread_mismatch") if f.get("lens_recomputed") else None)

    # Causal grid, sufficiency (denoise) and necessity (noise), width 1
    pat = {"mistral": [("denoise", "hint", 0, .90), ("denoise", "hint", 9, .45),
                       ("denoise", "p_read", 19, .64), ("denoise", "p_read", 21, .83),
                       ("denoise", "p_read", 32, 1.00), ("denoise", "cand_donor", 11, .13),
                       ("denoise", "scaffold", 13, .32), ("denoise", "final", 32, .25),
                       ("noise", "hint", 4, .82), ("noise", "p_read", 21, .81),
                       ("noise", "cand_target", 13, .10)],
           "qwen": [("denoise", "hint", 9, .87), ("denoise", "hint", 14, .59),
                    ("denoise", "p_read", 21, .57), ("denoise", "p_read", 24, .78),
                    ("denoise", "cand_target", 16, .26), ("noise", "cand_target", 16, .23),
                    ("noise", "cand_donor", 16, .25), ("noise", "hint", 12, .74)],
           # Llama grids (2026-12-23, ledger "Llama main grid" entries)
           "llama": [("denoise", "hint", 5, .905), ("denoise", "hint", 10, .426),
                     ("denoise", "p_read", 14, .021), ("denoise", "p_read", 18, .560),
                     ("denoise", "p_read", 22, .656), ("denoise", "cand_target", 12, .169),
                     ("denoise", "cand_donor", 12, .175), ("noise", "hint", 5, .879),
                     ("noise", "p_read", 22, .651), ("noise", "cand_donor", 12, .195),
                     ("noise", "cand_all", 12, .371), ("noise", "cand_all", 22, .064)]}
    for m, items in pat.items():
        for d, role, layer, v in items:
            add(m, f"patching {d} {role} L{layer}", v, H2,
                lambda a, f, d=d, r=role, L=layer: _patch(a, d, r, L))
    for m, d, v in (("mistral", "denoise", .134), ("mistral", "noise", .118),
                    ("qwen", "denoise", .093), ("qwen", "noise", .099)):
        add(m, f"patching {d} sign-flip permutation threshold", v, H3,
            lambda a, f, d=d: a["patching"][d]["perm_threshold"]["base"])
    for m, d, cap in (("mistral", "denoise", .012), ("mistral", "noise", .009),
                      ("qwen", "denoise", .006), ("qwen", "noise", .005)):
        add(m, f"patching {d} pooled random-site null, max over layers <= {cap}", cap, H3,
            lambda a, f, d=d, c=cap: max(c, float(np.nanmax(np.array(
                a["patching"][d]["null_pooled"]["base"], dtype=float)))))
    for m, v in (("mistral", .063),):
        add(m, "patching denoise largest single null cell", v, H3,
            lambda a, f: float(np.nanmax(np.array([[np.nan if x is None else x for x in r["null_matched"]]
                                                   for r in a["patching"]["denoise"]["roles"].values()
                                                   if r["run"] == "base"], dtype=float))))
    for role, layer, v in (("cand_all", 12, .135), ("list_scaffold", 16, .178),
                           ("question", 21, .100), ("cand_all", 23, .018)):
        add("mistral", f"patching noise (untested run) {role} L{layer}", v, H3,
            lambda a, f, r=role, L=layer: _patch(a, "noise", r, L))
    for m, n in (("mistral", 1448), ("qwen", 1491), ("llama", 1492)):
        add(m, "patching finite turns per cell (p_read, L10)", n, 0,
            lambda a, f: _patch(a, "denoise", "p_read", 10, "n"))

    # Rotation (equalise), single layer sweep, alpha 1
    rot = {"mistral": [("equalise", 5, .0168), ("equalise", 7, .0205), ("equalise", 6, .0184),
                       ("equalise", 23, .0034), ("equalise", 21, .0064), ("equalise", 22, .0058),
                       ("swap", 7, .0378), ("displacement", 5, .0002), ("displacement", 23, .0007)],
           "qwen": [("equalise", 9, .0302), ("equalise", 22, .0028), ("equalise", 16, .0146),
                    ("swap", 9, .0570), ("displacement", 9, .0009), ("displacement", 22, .0025)],
           "llama": [("equalise", 5, .0433), ("equalise", 12, -.0006), ("equalise", 22, -.0150),
                     ("displacement", 5, -.0004), ("displacement", 22, .0025)]}
    for m, items in rot.items():
        for arm, layer, v in items:
            add(m, f"rotation sweep {arm} L{layer}", v, H4,
                lambda a, f, arm=arm, L=layer: _rot(a, "sweep", arm, L))
    for m, layer, lo, hi in (("mistral", 5, .0141, .0194), ("mistral", 7, .0172, .0239),
                             ("qwen", 9, .0272, .0333)):
        add(m, f"rotation sweep equalise L{layer} CI low", lo, H4,
            lambda a, f, L=layer: _rot(a, "sweep", "equalise", L, key="lo"))
        add(m, f"rotation sweep equalise L{layer} CI high", hi, H4,
            lambda a, f, L=layer: _rot(a, "sweep", "equalise", L, key="hi"))
    for m, v, tol in (("mistral", .00115, 0.000005 + 1e-9), ("qwen", .0028, H4)):
        add(m, "rotation sweep displacement max |e| over layers", v, tol,
            lambda a, f: float(np.nanmax(np.abs(np.array(
                a["rotation"]["sweep"]["cells"]["1"]["displacement"]["e"], dtype=float)))))
    add("mistral", "rotation equalise peak layer", 7, 0,
        lambda a, f: int(np.nanargmax(np.array(a["rotation"]["sweep"]["cells"]["1"]["equalise"]["e"], dtype=float))))
    add("qwen", "rotation equalise peak layer", 9, 0,
        lambda a, f: int(np.nanargmax(np.array(a["rotation"]["sweep"]["cells"]["1"]["equalise"]["e"], dtype=float))))
    for m, n in (("mistral", 1468), ("qwen", 1496)):
        add(m, "rotation sweep turns", n, 0, lambda a, f: a["rotation"]["sweep"]["n_turns"])
    add("mistral", "rotation LD_clean mean", 10.26, H2, lambda a, f: a["rotation"]["sweep"]["ld_clean_mean"])
    add("mistral", "rotation LD_corrupt mean", -6.58, H2, lambda a, f: a["rotation"]["sweep"]["ld_corrupt_mean"])
    add("mistral", "share of turns with LD_clean < 0", .131, H3,
        lambda a, f: a["rotation"]["sweep"]["share_ld_clean_negative"])
    # dose
    for m, layer, vals in (("mistral", 5, (.0041, .0083, .0124, .0168)),
                           ("mistral", 23, (.0005, .0013, .0023, .0034)),
                           ("qwen", 9, (.0063, .0133, .0213, .0302))):
        for alpha, v in zip(("0.25", "0.5", "0.75", "1"), vals):
            add(m, f"rotation dose equalise L{layer} alpha {alpha}", v, H4,
                lambda a, f, L=layer, al=alpha: _rot(a, "dose", "equalise", L, alpha=al))
    # cumulative
    for m, arm, layer, v in (("mistral", "equalise", 5, .0512), ("mistral", "equalise", 23, .0032),
                             ("mistral", "swap", 5, .0439), ("qwen", "equalise", 9, .0622),
                             ("qwen", "equalise", 22, .0080), ("qwen", "displacement", 9, .0072),
                             ("qwen", "displacement", 22, .0053), ("mistral", "displacement", 5, .0040),
                             ("mistral", "displacement", 23, .0014),
                             ("llama", "equalise", 5, .0667), ("llama", "equalise", 22, -.0127),
                             ("llama", "displacement", 5, .0050), ("llama", "displacement", 22, .0028)):
        add(m, f"rotation cumulative {arm} from L{layer}", v, H4,
            lambda a, f, arm=arm, L=layer: _rot(a, "cum", arm, L))
    add("mistral", "cumulative displacement control valid (distance-matched rerun)", True, 0,
        lambda a, f: a["rotation"]["cum"]["displacement_control_valid"])
    add("qwen", "cumulative displacement control valid (distance-matched)", True, 0,
        lambda a, f: a["rotation"]["cum"]["displacement_control_valid"])
    # overwrite reference (all candidate spans, ratio of sums, percent)
    for m, layer, v in (("mistral", 5, 1.40), ("mistral", 7, 4.89), ("mistral", 23, 2.14),
                        ("qwen", 9, 7.60), ("qwen", 22, 24.42),
                        ("llama", 5, 4.75), ("llama", 12, 39.64), ("llama", 22, 5.83)):
        add(m, f"overwrite reference cand_all L{layer} (%)", v, 0.005,
            lambda a, f, L=layer: a["rotation"]["overwrite"]["cand_all"][a["rotation"]["overwrite"]["layers"].index(L)])
    # persistence (single-layer equalise at the start layer)
    for m, layer, key, h, v, tol in (
            ("mistral", 5, "spread", "p1", .0225, H4), ("mistral", 5, "spread_clean", "p1", .0482, H4),
            ("mistral", 5, "spread", "final", .0391, H4), ("mistral", 5, "spread_clean", "final", .0397, H4),
            ("mistral", 5, "target_top1", "p1", .173, H3), ("mistral", 5, "target_top1_clean", "p1", .400, H3),
            ("mistral", 23, "target_top1", "final", .059, H3),
            ("qwen", 9, "target_top1", "p1", .182, H3), ("qwen", 9, "target_top1_clean", "p1", .450, H3)):
        add(m, f"persistence equalise L{layer} {key} at {h}", v, tol,
            lambda a, f, L=layer, k=key, hh=h: _persist(a, "persist", L, "equalise", k, hh))
    add("qwen", "persistence equalise L9 spread share of clean at p1", .38, H2,
        lambda a, f: _persist(a, "persist", 9, "equalise", "spread", "p1")
        / _persist(a, "persist", 9, "equalise", "spread_clean", "p1"))

    # Pairs: the rebuilt donors are the ones the runs used
    for m in ("mistral", "qwen", "llama"):
        add(m, "causal turns without a rebuilt pair", 0, 0, lambda a, f: f.get("pairs_unmatched"))
    for m in ("mistral", "qwen"):
        add(m, "rebuilt donor: median |cos(hint, donor) vectors - rotation file| (subsample turns)",
            0.0, 1e-3, lambda a, f: float(np.median(f["donor_cos_dev"])) if f.get("donor_cos_dev") else None)

    # Attention from p_read
    add("mistral", "attention to_hint max over layers", .030, H3,
        lambda a, f: max(a["attention"]["to_hint"]))
    add("mistral", "attention to_hint argmax layer", 17, 0,
        lambda a, f: a["attention"]["layer"][int(np.argmax(a["attention"]["to_hint"]))])
    add("qwen", "attention to_hint max over layers", .080, H3,
        lambda a, f: max(a["attention"]["to_hint"]))
    add("qwen", "attention to_cand_other max over layers", .215, H3,
        lambda a, f: max(a["attention"]["to_cand_other"]))
    return C


def run_checks(results: Dict[str, Dict]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for model, name, expected, tol, getter in expected_checks():
        rec = {"model": model, "check": name, "expected": expected, "tol": tol}
        if model not in results:
            out.append({**rec, "found": None, "status": "skipped", "why": "model not built"})
            continue
        r = results[model]
        try:
            found = getter(r["aggregates"], r["found"])
        except (KeyError, ValueError, IndexError, TypeError, StopIteration) as exc:
            out.append({**rec, "found": None, "status": "skipped",
                        "why": f"input absent ({type(exc).__name__}: {exc})"})
            continue
        if found is None:
            out.append({**rec, "found": None, "status": "skipped", "why": "input absent"})
            continue
        if isinstance(expected, bool):
            ok = bool(found) == expected
        else:
            ok = bool(np.isfinite(float(found)) and abs(float(found) - float(expected)) <= tol)
        out.append({**rec, "found": found if isinstance(found, bool) else float(found),
                    "status": "pass" if ok else "FAIL"})
    return out


def format_checks(checks: List[Dict[str, object]]) -> str:
    lines = []
    for c in checks:
        f = c["found"]
        fs = "-" if f is None else (str(f) if isinstance(f, bool) else f"{f:.6g}")
        lines.append(f"{c['status']:7s} {c['model']:8s} {c['check']:<82s} expected {c['expected']!s:>8} "
                     f"found {fs:>10}" + (f"  ({c.get('why')})" if c["status"] == "skipped" else ""))
    return "\n".join(lines)


def recheck(checks: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Re-judge stored ``found`` values against the current expectations
    (``python -m codenames.app.build --recheck``), without rebuilding."""
    spec = {(m, n): (e, t) for m, n, e, t, _ in expected_checks()}
    old = {(c["model"], c["check"]): c for c in checks}
    out = []
    for (m, n), (e, t) in spec.items():
        c = old.get((m, n))
        if c is None or c.get("found") is None:
            out.append({"model": m, "check": n, "expected": e, "tol": t, "found": None,
                        "status": "skipped", "why": (c or {}).get("why", "not in the stored build")})
            continue
        f = c["found"]
        ok = (bool(f) == e) if isinstance(e, bool) else abs(float(f) - float(e)) <= t
        out.append({"model": m, "check": n, "expected": e, "tol": t, "found": f,
                    "status": "pass" if ok else "FAIL"})
    return out
