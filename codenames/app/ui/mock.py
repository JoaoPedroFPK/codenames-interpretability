"""Synthetic data in the workbench's view-model shape (see ``data.py``).

Used only when the real bundle (``codenames.app.store`` + ``app/data/``) is
absent, and in the UI tests. Aggregate curves follow the ledger's published
shapes so that the charts look like the real ones, but every per-board number
here is generated and the app shows a "mock data" banner whenever this module
is the source. Nothing from here may be quoted.
"""

from __future__ import annotations

import functools
from typing import Dict, List

import numpy as np

# Published top-1 curves (NUMBERS.md, geometry tier) give the mock its shape.
_TOP1 = {
    "mistral": [.266, .307, .409, .453, .462, .525, .444, .415, .419, .390, .307, .218, .183, .233, .237,
                .234, .304, .297, .311, .400, .451, .480, .494, .503, .496, .474, .439, .424, .398, .392,
                .347, .347, .221],
    "qwen": [.283, .261, .257, .344, .387, .407, .397, .394, .432, .505, .495, .438, .380, .432, .260,
             .325, .229, .260, .329, .417, .444, .499, .513, .505, .483, .454, .418, .267, .141],
    "llama": [.332, .418, .414, .518, .487, .532, .488, .349, .269, .275, .233, .206, .180, .200, .270,
              .287, .357, .464, .521, .519, .531, .550, .562, .559, .541, .524, .498, .488, .450, .442,
              .380, .334, .198],
}

MODELS = {
    "mistral": dict(label="Mistral-7B-Instruct-v0.2", short="Mistral", n_layers=32, peaks=[5, 23], trough=12,
                    emergence=19, gen_acc=0.617, parseable=0.877, patching=True, rotation=True),
    "qwen": dict(label="Qwen2.5-7B-Instruct", short="Qwen", n_layers=28, peaks=[9, 22], trough=16,
                 emergence=22, gen_acc=0.595, parseable=0.915, patching=True, rotation=True),
    "llama": dict(label="Llama-3.1-8B-Instruct", short="Llama", n_layers=32, peaks=[5, 22], trough=12,
                  emergence=18, gen_acc=0.640, parseable=0.962, patching=False, rotation=False),
}

_WORDS = (
    "bond capital sound well center comic cycle draft figure genius ghost millionaire ninja point press "
    "spring vacuum switch charge strike fall march scientist link drop row soul check spot novel tag beat "
    "boom sub king luck stock apple bank bark bat bear bed bell berry block board bolt boot bow box bridge "
    "bug button calf canada card carrot cast cat cell chair change chest china chocolate church circle "
    "cliff cloak club code cold concert contract cotton court cover crane crash cricket cross crown cycle "
    "dance date day death deck degree diamond dice dinosaur disease doctor dog dragon dress drill duck "
    "dwarf eagle egypt embassy engine england europe eye face fair fan fence field fighter film fire fish "
    "flute fly foot force forest fork france game gas germany giant glass glove gold grace grass greece "
    "green ground ham hand hawk head heart helicopter hole hollywood honey hood hook horn horse hospital "
    "hotel ice india iron ivory jack jam jet jupiter kangaroo ketchup key kid kiwi knife knight lab lap "
    "laser lawyer lead lemon leprechaun life light limousine line lion lock log london luck mail mammoth "
    "maple marble mass match mercury mexico microscope mine mint missile mole moon moscow mount mouse "
    "mouth mug nail needle net night note nurse nut octopus oil olive olympus opera orange organ palm "
    "pan pants paper parachute park part pass paste penguin phoenix piano pie pilot pin pipe pirate pistol "
    "pit pitch plane plastic plate platypus play plot pole pool port post pound princess pumpkin pupil "
    "pyramid queen rabbit racket ray revolution ring robin robot rock rome root rose roulette round "
    "ruler satellite saturn scale school scorpion screen scuba seal server shadow shakespeare shark ship "
    "shoe shop shot sink skyscraper slip slug smuggler snow snowman sock soldier space spell spider spike "
    "spine spy square stadium staff star state stick straw stream string suit superhero swing table "
    "tablet tail tap teacher telescope temple theater thief thumb tick tie time tokyo tooth torch tower "
    "track train triangle trip trunk tube turkey undertaker unicorn van vet wake wall war washer washington "
    "watch water wave web whale whip wind witch worm yard"
).split()
_HINTS = ("james ocean money music fruit castle winter metal travel jungle science theatre sport kitchen "
          "royal storm cinema forest garden machine medicine planet army bird army sky river city ancient "
          "magic fashion").split()

PATCH_ROLES = ["hint", "cand_target", "cand_donor", "final", "p_read", "scaffold", "generation"]
ARMS = ["equalise", "displacement", "swap", "hold_target"]
ATTN_ROLES = ["to_hint", "to_cand_target", "to_cand_other", "to_scaffold", "to_generation"]
N_BOARDS = 160


def _sig(x, mid, width):
    return 1.0 / (1.0 + np.exp(-(np.asarray(x, dtype=float) - mid) / width))


def _ci(curve, half):
    c = np.asarray(curve, dtype=float)
    return (c - half).tolist(), (c + half).tolist()


def _lens_curve(m: str) -> np.ndarray:
    L = MODELS[m]["n_layers"]
    layers = np.arange(L + 1)
    final = {"mistral": 0.70, "qwen": 0.649, "llama": 0.666}[m]
    mid = {"mistral": 19.0, "qwen": 23.3, "llama": 20.5}[m]
    return 0.072 + (final - 0.072) * _sig(layers, mid, 1.0)


def _patch_curves(m: str) -> Dict[str, np.ndarray]:
    L = MODELS[m]["n_layers"]
    x = np.arange(L + 1)
    if m == "mistral":
        hint = 0.92 * (1 - _sig(x, 9.2, 1.1))
        pread = 0.87 * _sig(x, 18.6, 0.9) + 0.13 * _sig(x, 30.5, 0.6)
        cand_t = 0.07 * np.exp(-((x - 13) / 2.5) ** 2)
        cand_d = 0.13 * np.exp(-((x - 11) / 2.2) ** 2)
        scaffold = 0.32 * np.exp(-((x - 13) / 3.5) ** 2)
        gen = np.maximum(pread * 0.97, 0.38 * _sig(x, 9, 2)) * (x > 2)
        final = 0.25 * _sig(x, 22, 3)
    else:
        hint = 1.0 * (1 - _sig(x, 14.8, 1.2))
        pread = 0.86 * _sig(x, 20.8, 0.8) + 0.14 * _sig(x, 26.6, 0.5)
        cand_t = 0.26 * np.exp(-((x - 16.5) / 2.3) ** 2)
        cand_d = 0.20 * np.exp(-((x - 16.0) / 2.5) ** 2)
        scaffold = np.full(L + 1, np.nan)
        gen = np.zeros(L + 1)
        final = pread.copy()
    return dict(hint=hint, cand_target=cand_t, cand_donor=cand_d, final=final, p_read=pread,
                scaffold=scaffold, generation=gen)


def _sweep(m: str) -> Dict[str, np.ndarray]:
    L = MODELS[m]["n_layers"]
    x = np.arange(L + 1)
    if m == "qwen":
        eq = np.array([0.07, 0.31, 0.41, 1.63, 1.71, 2.14, 1.83, 2.41, 2.73, 3.02, 2.53, 2.75, 2.78, 2.89,
                       2.75, 2.37, 1.46, 1.35, 1.50, 2.01, 1.98, 2.01, 0.28, 0.67, 0.59, 0.08, -0.51, -0.37,
                       0.0])
        disp = 0.05 + 0.2 * _sig(x, 20, 1.5) * (x < 26)
    else:
        eq = 2.0 * np.exp(-((x - 6.5) / 3.0) ** 2) + 0.6 * np.exp(-((x - 21) / 2.0) ** 2)
        eq[23] = 0.34
        eq[26:] = np.linspace(0.25, 0.0, L + 1 - 26)
        disp = 0.03 + 0.08 * np.exp(-((x - 19) / 4.0) ** 2)
    swap = eq * 1.7
    hold = -0.4 * eq
    return dict(equalise=eq, displacement=disp, swap=swap, hold_target=hold)


def manifest() -> dict:
    models = []
    for key, spec in MODELS.items():
        pending = []
        if key == "llama":
            pending.append("Llama was not patched or rotated (geometry and lens only).")
        if key == "mistral":
            pending.append("Cumulative rotation: the displacement control of the first run is invalid; the "
                           "matched-control rerun is pending.")
        if key == "qwen":
            pending.append("Overwrite reference for all of Qwen's candidate spans is pending.")
        models.append(dict(
            key=key, label=spec["label"], short=spec["short"], n_layers=spec["n_layers"],
            peaks=list(spec["peaks"]), trough=spec["trough"],
            methods=dict(geometry=True, vectors=True, lens=True, patching=spec["patching"],
                         rotation=spec["rotation"], cumulative=spec["rotation"],
                         persistence=spec["rotation"], attention=spec["patching"]),
            pending=pending,
        ))
    return dict(source="mock", n_turns=7703, models=models,
                samples=dict(patching=dict(mistral=1454, qwen=1496), rotation=dict(mistral=1468, qwen=1496),
                             vectors=100, lens=dict(mistral=6752, qwen=7051, llama=7407)))


@functools.lru_cache(maxsize=None)
def aggregates(model: str) -> dict:
    spec = MODELS[model]
    L = spec["n_layers"]
    layers = list(range(L + 1))
    top1 = np.array(_TOP1[model])
    lo, hi = _ci(top1, 0.011)
    out = dict(
        model=model, layers=layers,
        geometry=dict(top1=top1.tolist(), lo=lo, hi=hi,
                      margin=(top1 * 3.3).tolist(),
                      random_init=(0.07 + 0.004 * np.sin(np.arange(L + 1))).tolist()),
        generation=dict(accuracy=spec["gen_acc"], parseable=spec["parseable"], human=0.697),
    )
    lens_raw = _lens_curve(model)
    tuned = lens_raw + 0.02 * np.sin(np.arange(L + 1) / 3.0)
    out["lens"] = dict(
        raw=dict(top1=lens_raw.tolist(), lo=_ci(lens_raw, 0.011)[0], hi=_ci(lens_raw, 0.011)[1]),
        tuned=dict(top1=tuned.tolist(), lo=_ci(tuned, 0.011)[0], hi=_ci(tuned, 0.011)[1]),
        random_init=(0.068 + 0.003 * np.cos(np.arange(L + 1))).tolist(),
        shuffle_p975=0.081, emergence=dict(raw=spec["emergence"] + 1, tuned=spec["emergence"] + 2),
    )
    if spec["patching"]:
        curves = _patch_curves(model)
        den = {r: dict(mean=c.tolist(), lo=_ci(c, 0.04)[0], hi=_ci(c, 0.04)[1]) for r, c in curves.items()}
        noi = {r: dict(mean=(c * 0.97).tolist(), lo=_ci(c * 0.97, 0.04)[0], hi=_ci(c * 0.97, 0.04)[1])
               for r, c in curves.items()}
        if model == "mistral":
            x = np.arange(L + 1)
            extra = dict(cand_all=0.135 * np.exp(-((x - 12) / 3.5) ** 2) + 0.015,
                         list_scaffold=0.178 * np.exp(-((x - 16) / 1.2) ** 2),
                         question=0.1 * _sig(x, 18, 1.5) * (x < 32))
            for r, c in extra.items():
                noi[r] = dict(mean=c.tolist(), lo=_ci(c, 0.02)[0], hi=_ci(c, 0.02)[1])
        null = (0.01 * np.ones(L + 1)).tolist()
        out["patching"] = dict(denoise=den, noise=noi, null=dict(denoise=null, noise=null),
                               n=manifest()["samples"]["patching"][model],
                               perm_threshold=dict(denoise=0.134 if model == "mistral" else 0.093,
                                                   noise=0.118 if model == "mistral" else 0.099))
        attn = dict(
            to_hint=(0.03 * np.exp(-((np.arange(L + 1) - (19 if model == "mistral" else 22)) / 2.0) ** 2)).tolist(),
            to_cand_target=(0.05 * np.exp(-((np.arange(L + 1) - (20 if model == "mistral" else 23)) / 1.8) ** 2)).tolist(),
            to_cand_other=(0.1 * np.exp(-((np.arange(L + 1) - (19 if model == "mistral" else 23)) / 2.5) ** 2)).tolist(),
        )
        out["attention"] = attn
    else:
        out["patching"] = None
        out["attention"] = None
    if spec["rotation"]:
        sw = _sweep(model)
        sweep = {a: dict(mean=v.tolist(), lo=(v - 0.3).tolist(), hi=(v + 0.3).tolist()) for a, v in sw.items()}
        p1, p2 = spec["peaks"]
        dose_vals = {p1: [0.41, 0.83, 1.24, 1.68] if model == "mistral" else [0.63, 1.33, 2.13, 3.02],
                     p2: [0.05, 0.13, 0.23, 0.34] if model == "mistral" else [-0.04, 0.01, 0.11, 0.28]}
        dose = {str(k): dict(alpha=[0.25, 0.5, 0.75, 1.0], mean=v, lo=[a - 0.1 for a in v],
                             hi=[a + 0.1 for a in v]) for k, v in dose_vals.items()}
        if model == "qwen":
            starts = [0, 9, 16, 22]
            cum = dict(equalise=[7.29, 6.22, 3.62, 0.80], displacement=[0.96, 0.72, 0.50, 0.53],
                       swap=[7.10, 7.05, 3.83, 1.48], hold_target=[-1.23, -1.05, -0.28, 0.28])
            valid = True
        else:
            starts = [0, 5, 7, 12, 23]
            cum = dict(equalise=[5.72, 5.12, 4.42, 2.18, 0.32], displacement=[None] * 5,
                       swap=[4.81, 4.39, 4.03, 1.79, 0.26], hold_target=[-1.74, -1.69, -1.56, -0.48, -0.01])
            valid = False
        cumulative = dict(start=starts, valid_control=valid,
                          arms={a: dict(mean=v, lo=[None if x is None else x - 0.5 for x in v],
                                        hi=[None if x is None else x + 0.5 for x in v]) for a, v in cum.items()},
                          single={a: [sw[a][s] for s in starts] for a in ARMS})
        pers_starts = [5, 7, 23] if model == "mistral" else [9, 16, 22]
        shares = {5: [0.47, 0.62, 0.74, 0.98], 7: [0.33, 0.45, 0.71, 0.97], 23: [0.23, 0.34, 0.45, 0.86],
                  9: [0.38, 0.48, 0.56, 0.97], 16: [0.22, 0.28, 0.45, 0.94], 22: [0.66, 0.73, 0.83, 0.90]}
        persistence = {str(s): dict(offsets=["l+1", "l+2", "l+4", "final"],
                                    layers=[s + 1, s + 2, s + 4, L], share=shares[s]) for s in pers_starts}
        out["rotation"] = dict(sweep=sweep, dose=dose, cumulative=cumulative, persistence=persistence,
                               n=manifest()["samples"]["rotation"][model],
                               overwrite=dict(layers=[5, 7, 23], cand_all=[1.40, 4.89, 2.14]) if model == "mistral"
                               else None)
    else:
        out["rotation"] = None
    return out


@functools.lru_cache(maxsize=1)
def _boards() -> List[dict]:
    rng = np.random.default_rng(2026)
    boards = []
    first = dict(row_id=0, hint="james",
                 candidates=sorted("bond capital sound well center comic cycle draft figure genius ghost "
                                   "millionaire ninja point press spring vacuum".split()),
                 targets=["bond"])
    boards.append(first)
    used = set()
    for i in range(1, N_BOARDS):
        n = int(rng.integers(11, 19))
        cands = sorted(set(rng.choice(_WORDS, size=n, replace=False).tolist()))
        hint = str(rng.choice(_HINTS))
        n_t = 1 if rng.random() < 0.8 else 2
        targets = sorted(rng.choice(cands, size=n_t, replace=False).tolist())
        row_id = int(14 + i * 47)
        while row_id in used:
            row_id += 1
        used.add(row_id)
        boards.append(dict(row_id=row_id, hint=hint, candidates=cands, targets=targets))
    return boards


def _has(model: str, i: int) -> dict:
    spec = MODELS[model]
    single = True
    return dict(board=True, geometry=True, vectors=i % 3 == 0, lens=i % 9 != 4,
                patching=spec["patching"] and i % 2 == 0 and single,
                rotation=spec["rotation"] and i % 2 == 0,
                attention=spec["patching"] and i % 3 != 1)


@functools.lru_cache(maxsize=1)
def board_index() -> List[dict]:
    rows = []
    for i, b in enumerate(_boards()):
        rng = np.random.default_rng(1000 + i)
        models = {}
        for m in MODELS:
            correct = bool(rng.random() < MODELS[m]["gen_acc"])
            others = [c for c in b["candidates"] if c not in b["targets"]]
            answer = b["targets"][0] if correct else (str(rng.choice(others)) if rng.random() > 0.1 else None)
            has = _has(m, i)
            if len(b["targets"]) > 1:
                has["patching"] = has["rotation"] = False
            models[m] = dict(answer=answer, correct=correct if answer is not None else None, has=has)
        rows.append(dict(row_id=b["row_id"], hint=b["hint"], targets=b["targets"], candidates=b["candidates"],
                         n_candidates=len(b["candidates"]), models=models))
    return rows


def _prompt_tokens(hint: str, cands: List[str], answer: str, model: str) -> List[dict]:
    toks: List[dict] = []

    def add(text, role):
        toks.append(dict(t=text, role=role))
    add("[INST]" if model == "mistral" else "<|im_start|>user\n", "prefix")
    add(" You are playing the game Codenames.\n The hint is:", "prefix")
    add(" " + hint, "hint")
    add("\n The possible words are:\n", "post_hint")
    for k, c in enumerate(cands):
        add(f" {k + 1}.", "list_scaffold")
        add(" " + c, "candidate")
    add("\n Which word best matches the hint?\n Only output the word.", "question")
    add(" [/INST]" if model == "mistral" else "<|im_end|>\n<|im_start|>assistant\n", "final")
    if model == "mistral":
        add(' The word that best matches the hint "', "scaffold")
        add(hint, "scaffold")
        add('" is "', "p_read")
    add(answer or "?", "answer")
    return toks


@functools.lru_cache(maxsize=512)
def board(model: str, row_id: int) -> dict:
    idx = {b["row_id"]: i for i, b in enumerate(board_index())}
    if row_id not in idx:
        raise KeyError(row_id)
    i = idx[row_id]
    b = board_index()[i]
    spec = MODELS[model]
    info = b["models"][model]
    has = info["has"]
    L = spec["n_layers"]
    rng = np.random.default_rng(row_id * 7 + len(model))
    cands = b["candidates"]
    n = len(cands)
    x = np.arange(L + 1)
    p1, p2 = spec["peaks"]
    t_idx = [cands.index(t) for t in b["targets"]]
    others = [k for k in range(n) if k not in t_idx]
    donor_k = int(rng.choice(others))
    # Cosines: an anisotropy baseline rising with depth, per-word noise, and a
    # target advantage with two humps.
    base = 0.15 + 0.35 * _sig(x, 8, 4) - 0.15 * _sig(x, L - 1, 0.7)
    word_noise = rng.normal(0, 1, size=(1, n)) * 0.025 + rng.normal(0, 1, size=(L + 1, n)) * 0.012
    smooth = np.cumsum(rng.normal(0, 0.004, size=(L + 1, n)), axis=0)
    cos = base[:, None] + word_noise + smooth
    strength = rng.uniform(0.3, 1.6)
    hump = strength * (0.06 * np.exp(-((x - p1) / 2.5) ** 2) + 0.055 * np.exp(-((x - p2) / 3.0) ** 2) + 0.01)
    for k in t_idx:
        cos[:, k] += hump
    cos[:, donor_k] += 0.4 * hump
    cos = np.clip(cos, -1, 1)
    out = dict(row_id=row_id, model=model, hint=b["hint"], targets=b["targets"], candidates=cands,
               answer=info["answer"], correct=info["correct"], n_layers=L,
               donor=None, cosine=cos.round(5).tolist(), projection=None, lens=None, patching=None,
               rotation=None, attention=None, prompt=None)
    if has["vectors"]:
        proj = []
        ang = rng.uniform(0, 2 * np.pi, size=n)
        for layer in range(L + 1):
            pts = [[0.0, 0.0]]
            for k in range(n):
                r = float(np.degrees(np.arccos(np.clip(cos[layer, k], -1, 1))))
                a = ang[k] + 0.04 * layer
                pts.append([r * float(np.cos(a)), r * float(np.sin(a))])
            proj.append(pts)
        out["projection"] = dict(points=proj, method="hint_polar_procrustes", unit="degrees",
                                 explained=[0.3] * (L + 1))
    if has["lens"]:
        emerge = spec["emergence"]
        lens_raw = rng.normal(0, 1.0, size=(L + 1, n)) + 2.0 * x[:, None] / L
        winner = t_idx[0] if info["correct"] or info["answer"] is None else cands.index(info["answer"])
        lens_raw[:, winner] += 9.0 * _sig(x, emerge + rng.normal(0, 1), 0.9)
        tuned = lens_raw + rng.normal(0, 0.5, size=(L + 1, n)) + 1.0 * _sig(x, emerge - 2, 1.0)[:, None] * \
            (np.arange(n) == winner)[None, :]
        out["lens"] = dict(raw=lens_raw.round(3).tolist(), tuned=tuned.round(3).tolist())
    donor_row = None
    if has["patching"] or has["rotation"]:
        donor_hint = str(rng.choice(_HINTS))
        donor_row = dict(row_id=int(row_id + 5000), hint=donor_hint, target=cands[donor_k])
        out["donor"] = donor_row
        ld_clean = float(rng.normal(10.3, 6.0))
        ld_corrupt = float(rng.normal(-6.6, 4.0))
    if has["patching"]:
        curves = _patch_curves(model)
        den, noi = {}, {}
        for r, c in curves.items():
            jitter = rng.normal(0, 0.08, size=L + 1)
            den[r] = (np.where(np.isnan(c), np.nan, np.clip(c + jitter, -0.6, 1.5))).round(4).tolist()
            noi[r] = (np.where(np.isnan(c), np.nan, np.clip(c * 0.97 + rng.normal(0, 0.08, L + 1), -0.6, 1.5))
                      ).round(4).tolist()
        den = {r: [None if v != v else v for v in vals] for r, vals in den.items()}
        noi = {r: [None if v != v else v for v in vals] for r, vals in noi.items()}
        out["patching"] = dict(ld_clean=ld_clean, ld_corrupt=ld_corrupt, denoise=den, noise=noi,
                               roles=list(curves))
        clean = _prompt_tokens(b["hint"], cands, info["answer"], model)
        corrupt = _prompt_tokens(donor_row["hint"], cands, cands[donor_k], model)
        tgt, dnr = b["targets"][0], cands[donor_k]
        for seq in (clean, corrupt):
            for tok in seq:
                if tok["role"] == "candidate":
                    w = tok["t"].strip()
                    tok["role"] = "cand_target" if w == tgt else ("cand_donor" if w == dnr else "cand_other")
            if model == "qwen":
                # Qwen opens with the answer word: p_read is the last prompt token.
                for tok in seq:
                    if tok["role"] == "final":
                        tok["role"] = "p_read"
        out["prompt"] = dict(clean=clean, corrupt=corrupt)
    if has["rotation"]:
        sw = _sweep(model)
        denom = ld_clean - ld_corrupt
        arms = {}
        pool = cos.mean(axis=1)
        ct, cd = cos[:, t_idx[0]], cos[:, donor_k]
        for a in ARMS:
            eff = sw[a] / 100.0 + rng.normal(0, 0.01, size=L + 1)
            ld_int = ld_clean - eff * denom
            if a == "equalise":
                cta, cda = pool, pool
            elif a == "swap":
                cta, cda = cd, ct
            elif a == "hold_target":
                cta, cda = ct, pool
            else:
                cta, cda = ct, cd
            arms[a] = dict(ld=ld_int.round(4).tolist(), cos_target_after=np.asarray(cta).round(5).tolist(),
                           cos_donor_after=np.asarray(cda).round(5).tolist())
        agg = aggregates(model)["rotation"]
        cum = agg["cumulative"]
        persistence = {}
        for s, rec in agg["persistence"].items():
            s_i = int(s)
            spread_clean = [float(cos[min(lay, L)].std()) for lay in rec["layers"]]
            persistence[s] = dict(offsets=rec["offsets"], layers=rec["layers"],
                                  spread=[float(sc * sh * rng.uniform(0.85, 1.1)) for sc, sh in
                                          zip(spread_clean, rec["share"])],
                                  spread_clean=spread_clean,
                                  spread_at_layer=float(cos[s_i].std()))
        cumulative = dict(start=cum["start"], valid_control=cum["valid_control"],
                          arms={a: [None if v is None else ld_clean - (v / 100.0 + rng.normal(0, 0.01)) * denom
                                    for v in cum["arms"][a]["mean"]] for a in ARMS})
        dose = {k: dict(alpha=v["alpha"], ld=[ld_clean - (m / 100.0) * denom for m in v["mean"]])
                for k, v in agg["dose"].items()}
        out["rotation"] = dict(ld_clean=ld_clean, ld_corrupt=ld_corrupt, arms=arms,
                               cos_target_before=ct.round(5).tolist(), cos_donor_before=cd.round(5).tolist(),
                               cos_pool_mean=pool.round(5).tolist(), dose=dose, cumulative=cumulative,
                               persistence=persistence)
    if has["attention"]:
        agg = aggregates(model)["attention"]
        mass = {k: (np.clip(np.asarray(v) * rng.uniform(0.5, 1.5) + rng.normal(0, 0.003, L + 1), 0, 1)
                    ).round(4).tolist() for k, v in agg.items()}
        out["attention"] = mass
    return out
