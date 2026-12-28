"""Stage orchestration for the causal CLI (causal_spec.md §10).

Thin composition over the tested primitives: this module wires stages together
and owns file layout, but contains no methodology. Model loading is imported
lazily per stage so offline stages (``causal-analyze``) never touch torch.

Stage order, and the gate between them::

    causal-extract -> causal-scan -> causal-patch -> causal-steer
                                  \\-> causal-pilot (MUST pass before the full run)
                                                    -> causal-analyze
"""

import dataclasses
import json
import os
import re
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..contract import CONTRACT_V1

_PREFIXES = {"mistral": "mistral", "qwen": "qwen", "qwen_random": "random_qwen",
             "llama": "llama"}


def _prefix(model: str) -> str:
    return _PREFIXES[model]


# Output suffixes end up in file names on a Drive mount: keep them to a
# conservative character set (no path separators, no spaces).
_SUFFIX_RE = re.compile(r"^[A-Za-z0-9.-]+(?:_[A-Za-z0-9.-]+)*$")


def _number_tag(x: float) -> str:
    """``0.25`` -> ``0.25``, ``-8.0`` -> ``m8``: a sign that survives a filename."""
    return f"{float(x):g}".replace("-", "m")


def _parse_alphas(spec: str) -> List[float]:
    return [float(a) for a in str(spec).split(",") if a.strip()]


def _layer_tag(spec: str) -> str:
    """``all`` -> ``Lall``; ``23,5,5`` -> ``L5-23`` (sorted, deduplicated)."""
    if str(spec).strip().lower() == "all":
        return "Lall"
    wanted = sorted({int(x) for x in str(spec).split(",") if x.strip()})
    return "L" + "-".join(_number_tag(x) for x in wanted)


def default_steer_suffix(args) -> str:
    """The tag a ``causal-steer`` run gets when ``--output-suffix`` is not given.

    It encodes everything that distinguishes one steer job from another on the
    same model and condition, so two jobs can only share a file if they asked
    for the same thing. Before this existed every run wrote one fixed name, and
    the T3d dose job silently replaced the 33-layer sweep.
    """
    alphas = _parse_alphas(getattr(args, "alphas", ""))
    if getattr(args, "intervention", "additive") == "equalise":
        alpha_tag = "a" + "-".join(_number_tag(a) for a in (alphas or [1.0]))
        cum = "_cum" if getattr(args, "cumulative", False) else ""
        return f"{_layer_tag(getattr(args, 'layers', 'all'))}_{alpha_tag}{cum}"
    alpha_tag = "a" + "-".join(_number_tag(a) for a in alphas)
    layer = getattr(args, "layer", None)
    layer_tag = "Lnone" if layer is None else f"L{int(layer)}"
    return (f"{layer_tag}_{getattr(args, 'direction', 'lens')}_"
            f"{getattr(args, 'sites', 'from_hint')}_{alpha_tag}")


def steer_output_path(args) -> str:
    """Where ``causal-steer`` writes, with the run's suffix in the name.

    ``{prefix}_causal_equalise_{suffix}_{condition}.parquet`` (or
    ``_causal_steer_..._.csv`` for the additive mode). An explicit empty suffix
    gives the untagged legacy name, which is what the first Mistral T3d dose run
    wrote (``mistral_causal_equalise_no_social.parquet``); the recovered sweep
    is the same scheme with suffix ``sweep``.
    """
    prefix = _prefix(args.model)
    condition = getattr(args, "condition", "no_social")
    suffix = getattr(args, "output_suffix", None)
    if suffix is None:
        suffix = default_steer_suffix(args)
    suffix = str(suffix).strip()
    if suffix and not _SUFFIX_RE.match(suffix):
        raise SystemExit(
            f"--output-suffix {suffix!r}: use letters, digits, '.', '-' and "
            "single '_' separators only")
    tag = f"{suffix}_" if suffix else ""
    if getattr(args, "intervention", "additive") == "equalise":
        name = f"{prefix}_causal_equalise_{tag}{condition}.parquet"
    else:
        name = f"{prefix}_causal_steer_{tag}{condition}.csv"
    return os.path.join(args.output_dir, name)


def _refuse_to_overwrite(path: str, args) -> None:
    """Fail before the model loads if the output already exists.

    The output is written once, at the end (an interrupted equalise run leaves
    only shards, which ``--resume`` continues from), so an existing file is
    either a finished run (keep it) or a collision (the bug this guards). Only
    an explicit ``--overwrite`` replaces it.
    """
    if os.path.exists(path) and not getattr(args, "overwrite", False):
        raise SystemExit(
            f"refusing to overwrite {path}: pass --output-suffix to name this "
            "run differently, or --overwrite to replace it")


def grid_suffix(args) -> str:
    """The ``causal-patch --grid`` run tag; ``""`` is the original grid.

    Only grid commands carry it (``causal-steer``'s ``--output-suffix`` has
    its own default and its own names), so any other command gets ``""``.
    """
    if getattr(args, "command", None) not in ("causal-patch", "causal-analyze"):
        return ""
    suffix = str(getattr(args, "output_suffix", None) or "").strip()
    if suffix and not _SUFFIX_RE.match(suffix):
        raise SystemExit(
            f"--output-suffix {suffix!r}: use letters, digits, '.', '-' and "
            "single '_' separators only")
    return suffix


def _grid_names(base: str, prefix: str, scheme: str, condition: str,
                dsuf: str, suffix: str) -> Dict[str, str]:
    tag = f"{suffix}_" if suffix else ""
    return {
        "grid": os.path.join(
            base, f"{prefix}_causal_effects_grid_{scheme}_{tag}{condition}{dsuf}.parquet"),
        "nulls": os.path.join(
            base, f"{prefix}_causal_nulls_{scheme}_{tag}{condition}{dsuf}.parquet"),
        "grid_claims": os.path.join(
            base, f"{prefix}_causal_grid_claims_{scheme}_{tag}{condition}{dsuf}.csv"),
    }


def _paths(args) -> Dict[str, str]:
    prefix = _prefix(args.model)
    base = args.output_dir
    condition = getattr(args, "condition", "no_social")
    scheme = getattr(args, "scheme", "counterfactual")
    # The necessity direction (corrupt -> clean) gets its own grid files.
    direction = getattr(args, "direction", "denoise") or "denoise"
    dsuf = "" if direction == "denoise" else f"_{direction}"
    # A suffixed grid run (--output-suffix) writes beside the original grid,
    # never over it: {prefix}_causal_effects_grid_{scheme}_{suffix}_{condition}.
    grid_names = _grid_names(base, prefix, scheme, condition, dsuf, grid_suffix(args))
    return {
        "base": base,
        "prefix": prefix,
        "pairs": os.path.join(base, f"{prefix}_causal_pairs_{condition}.csv"),
        "corrupt_index": os.path.join(
            base, f"{prefix}_corrupt_{scheme}_{condition}_index.csv"),
        "scan": os.path.join(base, f"{prefix}_causal_scan_{scheme}_{condition}.npy"),
        "effects": os.path.join(
            base, f"{prefix}_causal_effects_{scheme}_{condition}.parquet"),
        **grid_names,
        "pilot": os.path.join(base, f"{prefix}_causal_pilot_{condition}.csv"),
        "claims": os.path.join(base, f"{prefix}_causal_claims_{condition}.csv"),
        "figures": os.path.join(base, "figures"),
    }


def _load_model(model_key: str):
    """Import and call the per-model loader. GPU stages only.

    Delegates to the CLI's MODEL_REGISTRY rather than guessing an attribute
    name: the loaders are named per model (``load_mistral_instruct``,
    ``load_qwen_random``, ...), not ``load_<key>``, and they live in
    per-model modules that are imported lazily so CLI startup does not pull in
    all seven model libraries.
    """
    from ..cli import _resolve_loader

    return _resolve_loader(model_key)()


# Default pilot draw size (§12.5); the confirmatory stages exclude exactly
# this seeded draw so no pilot turn re-enters the evidence sample.
PILOT_SAMPLE_SIZE = 150


def _sample(dataset: str, sample_size: Optional[int], seed: int,
            exclude_pilot_n: int = 0) -> pd.DataFrame:
    """Seeded draw; with ``exclude_pilot_n`` the pilot's own seeded draw is
    removed first (§12.5: "the n = 1,500 draw excludes every pilot turn").

    Both draws use the same seed, so without exclusion the pilot sample is a
    strict subset of the confirmatory sample — verified on the real corpus
    (all 150 pilot turns were inside the 1,500-turn draw).
    """
    from ..data import load_dataset

    df = load_dataset(dataset)
    if exclude_pilot_n > 0:
        pilot_ids = set(
            df.sample(n=min(exclude_pilot_n, len(df)), random_state=seed)
            ["row_id"].astype(int))
        df = df[~df["row_id"].astype(int).isin(pilot_ids)]
        if df.empty:
            raise ValueError(
                f"excluding the {len(pilot_ids)}-turn pilot draw removed every "
                "turn; for smoke runs on tiny datasets pass --pilot-n 0")
    contract = dataclasses.replace(
        CONTRACT_V1,
        sample_size=len(df) if sample_size is None else min(sample_size, len(df)),
        random_seed=seed,
    )
    return df.sample(
        n=contract.sample_size, random_state=contract.random_seed
    ).copy().reset_index(drop=True)


def _hint_token_counts(tokenizer, df: pd.DataFrame) -> Dict[int, int]:
    return {
        int(row.row_id): len(tokenizer.encode(str(row.output), add_special_tokens=False))
        for row in df.itertuples()
    }


def cmd_extract(args) -> int:
    from .extract import run_corrupted_extraction
    from .pairs import build_pair_table

    paths = _paths(args)
    os.makedirs(paths["base"], exist_ok=True)
    model, tokenizer, meta = _load_model(args.model)
    df = _sample(args.dataset, args.sample_size, args.seed,
                 exclude_pilot_n=getattr(args, "pilot_n", 0))

    pair_table = build_pair_table(
        df, _hint_token_counts(tokenizer, df), seed=args.seed, match_length=True
    )
    pair_table.to_csv(paths["pairs"], index=False)
    print(f"  pair table: {len(pair_table)}/{len(df)} turns paired -> {paths['pairs']}")

    out = run_corrupted_extraction(
        model=model, tokenizer=tokenizer, df_sample=df, pair_table=pair_table,
        base_dir=paths["base"], prefix=paths["prefix"], mode=args.condition,
        chat_template_strategy=meta["chat_template_strategy"],
        num_layers=meta["num_layers"], hidden_dim=meta["hidden_dim"],
        scheme=args.scheme, noise_sigma=args.noise_sigma, seed=args.seed,
    )
    print(f"  corrupted dump: {out['hidden']}")
    return 0


def _generation_csv(args, paths) -> Optional[str]:
    """Recorded generations, which fix the answer position p* (spec §4.1).

    Explicit flag wins; otherwise the conventional per-model path is used when
    it exists. Absent generations are not an error -- the random-init null has
    none by construction -- but they downgrade the readout to the generating
    position, so the caller says so out loud rather than leaving it implicit.
    """
    explicit = getattr(args, "generation_csv", None)
    if explicit:
        return explicit
    if getattr(args, "no_generations", False):
        print("  [p*] --no-generations: measuring at the generating position")
        return None
    guess = os.path.join(
        paths["base"], f"{paths['prefix']}_generation_{args.condition}.csv")
    if os.path.exists(guess):
        print(f"  [p*] answer position resolved from {guess}")
        return guess
    print(f"  [p*] no generations at {guess}; measuring at the GENERATING "
          f"position, which is the §4.1 secondary channel, not the primary one")
    return None


def cmd_scan(args) -> int:
    """Stage 1: attribution screen. Carries no inferential claim (§3.4)."""
    from .stages import run_scan_stage

    paths = _paths(args)
    os.makedirs(paths["base"], exist_ok=True)
    model, tokenizer, meta = _load_model(args.model)
    df = _sample(args.dataset, getattr(args, "sample_size", None), args.seed,
                 exclude_pilot_n=getattr(args, "pilot_n", 0))

    grid, loci = run_scan_stage(
        model=model, tokenizer=tokenizer, df_sample=df,
        chat_template_strategy=meta["chat_template_strategy"],
        mode=args.condition, seed=args.seed, top_k=args.top_k,
        per_layer=bool(getattr(args, 'per_layer', False)),
        generation_csv=_generation_csv(args, paths),
    )
    np.save(paths["scan"], grid)
    loci_path = paths["scan"].replace(".npy", "_loci.csv")
    loci.to_csv(loci_path, index=False)
    print(f"  grid {grid.shape} -> {paths['scan']}")
    print(f"  {len(loci)} candidate loci (SCREEN ONLY) -> {loci_path}")
    return 0


def cmd_patch(args) -> int:
    """Stage 2: real patches on the candidate loci. The evidence stage."""
    from .stages import run_patch_stage

    if getattr(args, "grid", False):
        return _cmd_patch_grid(args)

    paths = _paths(args)
    os.makedirs(paths["base"], exist_ok=True)
    loci_path = paths["scan"].replace(".npy", "_loci.csv")
    if not os.path.exists(loci_path):
        raise FileNotFoundError(
            f"no candidate loci at {loci_path}; run causal-scan first")
    loci = pd.read_csv(loci_path)

    model, tokenizer, meta = _load_model(args.model)
    df = _sample(args.dataset, args.sample_size, args.seed,
                 exclude_pilot_n=getattr(args, "pilot_n", 0))
    widths = tuple(int(w) for w in str(args.window_widths).split(",") if w.strip())

    effects = run_patch_stage(
        model=model, tokenizer=tokenizer, df_sample=df,
        chat_template_strategy=meta["chat_template_strategy"],
        mode=args.condition, seed=args.seed, loci=loci, window_widths=widths,
        checkpoint_dir=os.path.join(paths["base"], "checkpoints"),
        prefix=paths["prefix"], resume=bool(getattr(args, "resume", False)),
        generation_csv=_generation_csv(args, paths),
    )
    effects.to_parquet(paths["effects"], index=False)
    finite = int(effects["effect"].notna().sum())
    print(f"  {len(effects)} patch measurements ({finite} finite) "
          f"over {effects['row_id'].nunique()} turns -> {paths['effects']}")
    return 0


def _cmd_patch_grid(args) -> int:
    """Stage 2 (grid mode): every role at every layer, plus matched nulls."""
    from .grid import parse_null_exclude, parse_roles, run_grid_stage

    paths = _paths(args)
    os.makedirs(paths["base"], exist_ok=True)
    roles = parse_roles(args.roles)
    null_exclude = parse_null_exclude(getattr(args, "null_exclude_roles", None))
    # Both files are checked before the model loads: a second grid run without
    # its own --output-suffix would otherwise replace the original grid.
    for key in ("grid", "nulls"):
        _refuse_to_overwrite(paths[key], args)
    model, tokenizer, meta = _load_model(args.model)
    df = _sample(args.dataset, args.sample_size, args.seed,
                 exclude_pilot_n=getattr(args, "pilot_n", 0))
    widths = tuple(int(w) for w in str(args.window_widths).split(",") if w.strip())

    grid, nulls = run_grid_stage(
        model=model, tokenizer=tokenizer, df_sample=df,
        chat_template_strategy=meta["chat_template_strategy"],
        mode=args.condition, seed=args.seed, roles=roles, layers=args.layers,
        window_widths=widths, batch_size=int(getattr(args, "batch_size", 1)),
        direction=getattr(args, "direction", "denoise") or "denoise",
        checkpoint_dir=os.path.join(paths["base"], "checkpoints"),
        prefix=paths["prefix"], resume=bool(getattr(args, "resume", False)),
        generation_csv=_generation_csv(args, paths),
        null_exclude_roles=null_exclude, run_tag=grid_suffix(args),
    )
    grid.to_parquet(paths["grid"], index=False)
    nulls.to_parquet(paths["nulls"], index=False)
    finite = int(grid["effect"].notna().sum())
    print(f"  grid: {len(grid)} cells ({finite} finite) over "
          f"{grid['row_id'].nunique()} turns, roles {list(roles)} -> {paths['grid']}")
    print(f"  nulls: {len(nulls)} random-site cells -> {paths['nulls']}")
    return 0


def _requested_layers(spec: str, n_states: int) -> List[int]:
    """``"all"`` or a comma-separated list, bounded by the model's depth."""
    if str(spec).strip().lower() == "all":
        return list(range(n_states))
    wanted = [int(x) for x in str(spec).split(",") if x.strip()]
    return [layer for layer in wanted if 0 <= layer < n_states]


def cmd_steer(args) -> int:
    """Stage 3: dose-response with the four pre-registered control arms.

    ``--intervention equalise`` runs the geometric intervention of §5C instead:
    the candidate states are rotated until the hint is equidistant from all of
    them, which tests the paper's title question directly rather than through
    co-occurrence.
    """
    from .stages import run_equalise_stage, run_steer_stage

    equalise = getattr(args, "intervention", "additive") == "equalise"
    if not equalise and args.layer is None:
        raise SystemExit("--layer is required for --intervention additive")
    paths = _paths(args)
    os.makedirs(paths["base"], exist_ok=True)
    out_path = steer_output_path(args)
    _refuse_to_overwrite(out_path, args)
    alphas = tuple(_parse_alphas(args.alphas))
    model, tokenizer, meta = _load_model(args.model)
    df = _sample(args.dataset, args.sample_size, args.seed,
                 exclude_pilot_n=getattr(args, "pilot_n", 0))
    strategy = meta["chat_template_strategy"]
    if getattr(args, "single_bos", False):
        if strategy != "mistral_inst":
            raise SystemExit("--single-bos applies to the Mistral template only")
        strategy = "mistral_inst_1bos"

    if equalise:
        n_states = int(getattr(model.config, "num_hidden_layers", 0)) + 1
        layers = _requested_layers(getattr(args, "layers", "all"), n_states)
        if not layers:
            raise SystemExit(
                f"--layers {args.layers!r}: none of these exist on {args.model} "
                f"(hidden-state indices 0..{n_states - 1})")
        mode = ("cumulative from each start layer to the last block"
                if getattr(args, "cumulative", False) else "single layer")
        print(f"  equalise ({mode}) at layers {layers} of 0..{n_states - 1}, "
              f"alphas {list(alphas or (1.0,))} -> {out_path}")
        from .stages import EQUALISE_ARMS, UNRELATED_ARMS, _EqualiseCheckpoint
        arms = EQUALISE_ARMS
        if getattr(args, "arms", None):
            arms = tuple(a for x in args.arms.split(",") if x.strip()
                         for a in (UNRELATED_ARMS if x.strip() == "unrelated" else (x.strip(),)))
        split = [] if getattr(args, "subspace_split", False) else None
        # Keyed by the output name, so runs with different suffixes never
        # resume from, or delete, each other's shards.
        ckpt_dir = os.path.join(paths["base"], "checkpoints")
        ckpt_prefix = os.path.splitext(os.path.basename(out_path))[0]
        out = run_equalise_stage(
            split_rows=split,
            model=model, tokenizer=tokenizer, df_sample=df,
            chat_template_strategy=strategy,
            mode=args.condition, seed=args.seed, layers=layers,
            alphas=alphas or (1.0,),
            generation_csv=_generation_csv(args, paths),
            cumulative=bool(getattr(args, "cumulative", False)),
            arms=arms, max_turns=getattr(args, "max_turns", None),
            skip_turns=int(getattr(args, "skip_turns", 0) or 0),
            generate_tokens=int(getattr(args, "generate_tokens", 0) or 0),
            checkpoint_dir=ckpt_dir, prefix=ckpt_prefix,
            resume=bool(getattr(args, "resume", False)),
        )
        out.to_parquet(out_path, index=False)
        if split is not None:
            split_path = out_path.replace(".parquet", "_split.parquet")
            pd.DataFrame(split).to_parquet(split_path, index=False)
            print(f"  {len(split)} (turn, layer) rows of the subspace split -> {split_path}")
        # The outputs are on disk: the shards have done their job.
        _EqualiseCheckpoint(ckpt_dir, ckpt_prefix, args.condition, n_pairs=0,
                            split=None, signature={}).clear()
        col = "correct" if getattr(args, "generate_tokens", 0) else "ld_intervened"
        summary = (out[out["arm"].isin(["equalise", "clean"])]
                   .groupby("layer")[col].mean().round(3))
        print(f"  {len(out)} rows over {len(layers)} layers -> {out_path}")
        print(f"  mean LD after the primary arm, by layer:\n{summary.to_string()}")
        return 0

    out = run_steer_stage(
        model=model, tokenizer=tokenizer, df_sample=df,
        chat_template_strategy=meta["chat_template_strategy"],
        mode=args.condition, seed=args.seed, layer=args.layer,
        alphas=alphas, sites=args.sites,
    )
    out.to_csv(out_path, index=False)
    by_arm = out.groupby("arm")["changed"].mean().round(3).to_dict()
    print(f"  {len(out)} generations -> {out_path}")
    print(f"  change rate by arm: {by_arm}")
    return 0


def cmd_pilot(args) -> int:
    """Run the §12.5 gate and print the P1-P8 table plus the launch verdict."""
    from .pilot import pilot_verdict, run_pilot

    paths = _paths(args)
    os.makedirs(paths["base"], exist_ok=True)
    model, tokenizer, meta = _load_model(args.model)
    df = _sample(args.dataset, args.sample_size, args.seed,
                 exclude_pilot_n=getattr(args, "pilot_n", 0))

    if getattr(args, "no_generations", False):
        # Explicit opt-out only (random-init null). P1 is reported as n/a.
        generation_csv = None
    else:
        generation_csv = getattr(args, "generation_csv", None)
    if generation_csv is None and not getattr(args, "no_generations", False):
        generation_csv = os.path.join(
            paths["base"], f"{paths['prefix']}_generation_{args.condition}.csv")
    if not os.path.exists(generation_csv):
        raise FileNotFoundError(
            f"pilot check P1 needs the recorded generations at {generation_csv}; "
            "pass --generation-csv to point at them"
        )

    report, results = run_pilot(
        model=model, tokenizer=tokenizer, df_sample=df,
        generation_csv=generation_csv, base_dir=paths["base"],
        prefix=paths["prefix"], mode=args.condition,
        chat_template_strategy=meta["chat_template_strategy"],
        num_layers=meta["num_layers"], hidden_dim=meta["hidden_dim"],
        seed=args.seed,
    )

    print("\n" + report.to_string(index=False))
    verdict = pilot_verdict(results)
    print(f"\n  pairs measured: {results.get('n_pairs')}")
    print(f"  throughput:     {results.get('P8_fwd_per_s', 0):.1f} forwards/s")
    if verdict["launch_full_run"]:
        print("\n  GATE PASSED - the confirmatory run may be launched.")
    else:
        print(f"\n  GATE FAILED on {', '.join(verdict['blocking_failures'])} "
              "- fix the pipeline; do NOT run the confirmatory stages.")
    if verdict["attribution_shortcut_lost"]:
        print("  NOTE: attribution screen unreliable - re-cost before proceeding (§3.3.4).")
    if verdict["rq2_bounded_negative"]:
        print("  NOTE: steering inert - RQ2 becomes a bounded negative (§2.1 row 4).")

    report_path = getattr(args, "report_path", None) or paths["pilot"]
    report.to_csv(report_path, index=False)
    print(f"\n  report -> {report_path}")
    return 0 if verdict["launch_full_run"] else 1


def cmd_analyze(args) -> int:
    """Offline: apply the §3.4 claim gate to saved per-turn effects."""
    from .analysis import benjamini_hochberg, claim_gate, cluster_bootstrap_ci

    if getattr(args, "grid", False):
        return _cmd_analyze_grid(args)

    paths = _paths(args)
    if not os.path.exists(paths["effects"]):
        raise FileNotFoundError(
            f"no per-turn effects at {paths['effects']}; run causal-patch first"
        )

    effects = pd.read_parquet(paths["effects"])
    required = {"layer", "role", "row_id", "effect"}
    missing = required - set(effects.columns)
    if missing:
        raise ValueError(f"effects table missing columns {sorted(missing)}")

    rows: List[Dict[str, object]] = []
    for (layer, role), block in effects.groupby(["layer", "role"]):
        values = block["effect"].to_numpy(dtype=float)
        finite = np.isfinite(values)
        if not finite.any():
            continue
        low, high = cluster_bootstrap_ci(
            values[finite], block["row_id"].to_numpy()[finite],
            n_boot=args.n_boot, seed=args.seed,
        )
        rows.append({
            "layer": int(layer), "role": str(role),
            "mean_effect": float(values[finite].mean()),
            "ci_low": low, "ci_high": high,
            "excludes_zero": bool(low > 0 or high < 0),
            "n_turns": int(finite.sum()),
        })

    table = pd.DataFrame(rows)
    if table.empty:
        print("  no finite effects; nothing to claim")
        table.to_csv(paths["claims"], index=False)
        return 0

    # Two-sided bootstrap p-value proxy from the CI, then BH across the grid.
    table["p_proxy"] = np.where(table["excludes_zero"], 0.01, 0.5)
    table["survives_fdr"] = benjamini_hochberg(table["p_proxy"], q=args.q)
    table["claimed"] = [
        claim_gate({
            "survives_fdr": bool(r.survives_fdr),
            "beats_random_site": bool(r.excludes_zero),
            "stable_across_orderings": bool(r.get("stable_across_orderings", False)),
            "confirmed_real_patch": True,
        })
        for _, r in table.iterrows()
    ]
    table.to_csv(paths["claims"], index=False)
    print(f"  {int(table['claimed'].sum())}/{len(table)} sites pass the claim gate "
          f"-> {paths['claims']}")
    return 0


def _cmd_analyze_grid(args) -> int:
    """Offline analysis of the role x layer grid (§3.4, all four ingredients)."""
    from .analysis import analyze_grid

    paths = _paths(args)
    grid, nulls, claims_path = load_grid_runs(args, paths)
    table = analyze_grid(grid, nulls, n_boot=args.n_boot, n_perm=args.n_perm,
                         q=args.q, seed=args.seed)
    table.to_csv(claims_path, index=False)
    paths = dict(paths, grid_claims=claims_path)
    print(f"  {int(table['survives_fdr'].sum())}/{len(table)} cells survive BH "
          f"(q={args.q}); {int(table['beats_random_site'].sum())} beat the matched "
          f"random-site null; {int(table['exceeds_perm_threshold'].sum())} exceed the "
          f"permutation max-statistic -> {paths['grid_claims']}")
    return 0


def load_grid_runs(args, paths):
    """``(grid, nulls, claims_path)`` for ``causal-analyze --grid``.

    Without ``--merge-suffixes`` this reads the one grid named by
    ``--output-suffix``. With it, the listed suffixed runs are read as well
    and stacked by ``grid.merge_grid_runs`` (same draw, disjoint cells, each
    cell matched to its own run's null); the claims file is then tagged with
    every run, e.g. ``..._grid_claims_counterfactual_base_untested_no_social.csv``.
    """
    from .grid import merge_grid_runs

    extra = [s.strip() for s in str(getattr(args, "merge_suffixes", "") or "").split(",")
             if s.strip()]
    base_suffix = grid_suffix(args)
    suffixes = [base_suffix] + [s for s in extra if s != base_suffix]
    condition = getattr(args, "condition", "no_social")
    scheme = getattr(args, "scheme", "counterfactual")
    direction = getattr(args, "direction", "denoise") or "denoise"
    dsuf = "" if direction == "denoise" else f"_{direction}"
    runs = []
    for suffix in suffixes:
        if suffix and not _SUFFIX_RE.match(suffix):
            raise SystemExit(f"--merge-suffixes: {suffix!r} is not a valid suffix")
        names = _grid_names(paths["base"], paths["prefix"], scheme, condition, dsuf, suffix)
        for key in ("grid", "nulls"):
            if not os.path.exists(names[key]):
                raise FileNotFoundError(
                    f"no grid artefact at {names[key]}; run causal-patch --grid first")
        runs.append((suffix, pd.read_parquet(names["grid"]), pd.read_parquet(names["nulls"])))
    if len(runs) == 1:
        return runs[0][1], runs[0][2], paths["grid_claims"]
    grid, nulls = merge_grid_runs(runs)
    tag = "_".join(s or "base" for s in suffixes)
    claims = _grid_names(paths["base"], paths["prefix"], scheme, condition, dsuf,
                         tag)["grid_claims"]
    print(f"  merged grid runs {[s or 'base' for s in suffixes]}: "
          f"{grid['role'].nunique()} roles over {grid['row_id'].nunique()} turns")
    return grid, nulls, claims


_DISPATCH = {
    "causal-extract": cmd_extract,
    "causal-scan": cmd_scan,
    "causal-patch": cmd_patch,
    "causal-steer": cmd_steer,
    "causal-pilot": cmd_pilot,
    "causal-analyze": cmd_analyze,
}


def dispatch(args) -> int:
    handler = _DISPATCH.get(args.command)
    if handler is None:
        raise ValueError(f"unknown causal command {args.command!r}")
    return handler(args)
