"""Full role x layer real-patch grid with matched nulls (causal_spec.md §3.3, §5A).

The confirmatory patch stage (``stages.run_patch_stage``) patches only the
loci the attribution scan surfaced -- under ``--per-layer`` one role per
layer. That leaves most cells of the (layer, role) grid untested: answer
positions were never patched at L4-15, the hint span never beyond L9, the
target-candidate span never at all. The grid stage patches EVERY requested
role at EVERY layer on the confirmatory draw, independent of the scan, and
runs the random-site baseline (§3.3.1) on the same turns so the paired
contrast of §3.4 exists per cell.

Roles are the ``basis.ROLES`` vocabulary plus two DERIVED roles that split the
teacher-forced answer span around the readout (pre-submission task T3b):

* ``p_read`` -- the single position whose logits are read (``p*-1``);
* ``scaffold`` -- the teacher-forced tokens BEFORE ``p_read``. Tokens after
  the readout cannot reach a causal readout, so they are excluded rather than
  padding the token count; a word-first turn therefore has no scaffold and
  the cell is NaN, not a measured zero.

``generation`` (all teacher-forced tokens, incl. ``p_read``) is kept for
continuity with the confirmatory run.

Two more derived roles cut the ``question`` role at the end of the candidate
list (``basis.end_of_list_positions``): ``list_end`` (the token right after
the last candidate) and ``question_tail`` (the chat template's closing tokens
before the generating position). ``--roles untested`` is the set the original
grid never patched: ``post_hint, list_scaffold, cand_other, question`` plus
these two and ``cand_all`` (every candidate token together, the set the
equalise intervention rotates: its necessity is that intervention's ceiling). ``prefix`` is left out of it on purpose: every prefix token
precedes the hint, so under causal masking its states are identical in the
clean and corrupted runs and patching them is a no-op (e = 0 exactly).

Random-site null (§3.3.1): per turn, for each DISTINCT token count among the
tested roles present on that turn, draw that many positions from tokens whose
role is NOT under test and that sit before the readout, then patch that set at
every grid layer. Matching by count rather than by role means one null row
serves every role of the same width; the analysis joins on
``(row_id, n_positions)``. Positions are drawn once per (turn, count) with a
generator seeded from ``(seed, row_id)``, so a resumed run draws the same
sites -- the standing byte-identity rule.

The grid permutation null (§3.3.2) is a sign-flip max-statistic over the
saved per-turn effects and lives in ``analysis.permutation_max_null``;
swapping the clean/corrupt assignment on the GPU is NOT a null under the
symmetric counterfactual (it is the mirror-direction replicate).
"""

import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .basis import ROLES, end_of_list_positions, role_positions
from .metrics import logit_difference
from .pairs import substitute_hint
from .patch import layer_window, run_patch_many
from .positions import readout_index
from .stages import _Context

DERIVED_ROLES = ("p_read", "scaffold", "list_end", "question_tail", "cand_all")
# Every candidate token at once (cand_target + cand_donor + cand_other): the
# positions the equalise intervention rotates, so its necessity is the ceiling
# that intervention is a share of.
CANDIDATE_ROLES = ("cand_target", "cand_donor", "cand_other")
# Derived roles read their positions from basis.end_of_list_positions rather
# than from the role vector.
END_OF_LIST_ROLES = ("list_end", "question_tail")
GRID_ROLES = ("hint", "cand_target", "cand_donor", "final", "generation",
              "p_read", "scaffold")
# The prompt positions the original grid never patched (``--roles untested``).
UNTESTED_ROLES = ("post_hint", "list_scaffold", "cand_other", "question",
                  "list_end", "question_tail", "cand_all")
# The base roles behind GRID_ROLES. ``--null-exclude-roles grid`` keeps the
# random-site pool exactly the one the original grid drew from, so a run on
# other roles is matched against the same null.
GRID_NULL_EXCLUDE = ("hint", "cand_target", "cand_donor", "final", "generation")
NULL_ROLE = "random_site"
_ALL = "all"
_UNTESTED = "untested"
_TESTED = "tested"


def parse_roles(spec: str) -> Tuple[str, ...]:
    """``all`` -> the pre-registered grid set; ``untested`` -> the prompt
    positions that set leaves out; else a validated comma list."""
    if spec.strip() == _ALL:
        return GRID_ROLES
    if spec.strip() == _UNTESTED:
        return UNTESTED_ROLES
    allowed = set(ROLES) | set(DERIVED_ROLES)
    out = []
    for name in (s.strip() for s in spec.split(",")):
        if not name:
            continue
        if name == NULL_ROLE:
            raise ValueError(f"'{NULL_ROLE}' is the null, never a treatment role")
        if name not in allowed:
            raise ValueError(f"unknown role {name!r}; choose from "
                             f"{sorted(allowed)}, 'all' or 'untested'")
        out.append(name)
    if not out:
        raise ValueError("no roles requested")
    return tuple(out)


def parse_null_exclude(spec: Optional[str]) -> Optional[Tuple[str, ...]]:
    """``--null-exclude-roles``: ``tested`` (default) -> None, the original rule
    (the pool is every role not under test); ``grid`` -> the base roles of the
    original grid; else a comma list of base roles."""
    if spec is None or spec.strip() in ("", _TESTED):
        return None
    if spec.strip() == "grid":
        return GRID_NULL_EXCLUDE
    out = []
    for name in (s.strip() for s in spec.split(",")):
        if not name:
            continue
        if name not in ROLES:
            raise ValueError(f"--null-exclude-roles: {name!r} is not a base role; "
                             f"choose from {list(ROLES)}, 'tested' or 'grid'")
        out.append(name)
    return tuple(out)


def parse_layers(spec: str, n_layers: int) -> List[int]:
    """``all`` -> every cached index (embedding + blocks); else a comma list."""
    if spec.strip() == _ALL:
        return list(range(n_layers))
    out = []
    for token in (s.strip() for s in spec.split(",")):
        if not token:
            continue
        layer = int(token)
        if not 0 <= layer < n_layers:
            raise ValueError(f"layer {layer} outside [0, {n_layers})")
        out.append(layer)
    if not out:
        raise ValueError("no layers requested")
    return out


def grid_role_positions(by_role: Dict[str, List[int]], p_read: int,
                        roles: Sequence[str],
                        end_of_list: Optional[Dict[str, List[int]]] = None,
                        ) -> Dict[str, List[int]]:
    """Token indices per requested role, adding the derived roles.

    ``end_of_list`` carries ``basis.end_of_list_positions`` for the
    ``list_end`` / ``question_tail`` roles. Roles absent from the turn are
    omitted (recorded as NaN by the caller).
    """
    out: Dict[str, List[int]] = {}
    for role in roles:
        if role in END_OF_LIST_ROLES:
            positions = [p for p in (end_of_list or {}).get(role, []) if p < p_read]
            if positions:
                out[role] = positions
        elif role == "cand_all":
            positions = sorted(p for r in CANDIDATE_ROLES for p in by_role.get(r, []))
            if positions:
                out[role] = positions
        elif role == "p_read":
            out[role] = [int(p_read)]
        elif role == "scaffold":
            before = [p for p in by_role.get("generation", []) if p < p_read]
            if before:
                out[role] = before
        else:
            positions = by_role.get(role)
            if positions:
                out[role] = list(positions)
    return out


def random_site_positions(by_role: Dict[str, List[int]], *, p_read: int,
                          tested_roles: Sequence[str], k: int,
                          rng: np.random.Generator,
                          exclude_positions: Sequence[int] = ()) -> List[int]:
    """``k`` positions (fewer if not enough exist) drawn from tokens whose role
    is not in ``tested_roles``, that precede the readout, and that are not in
    ``exclude_positions``.

    ``tested_roles`` names the BASE roles kept out of the pool. Under the
    original rule they are the roles under test; under
    ``--null-exclude-roles`` they are a fixed list, and ``exclude_positions``
    then removes the tokens of the roles this draw is matched to, so a null
    never contains the very sites it is compared with.
    """
    tested = set(tested_roles)
    skip = {int(p) for p in exclude_positions}
    eligible = sorted({
        int(p) for role, positions in by_role.items()
        if role not in tested and role not in DERIVED_ROLES
        for p in positions if p < p_read and int(p) not in skip
    })
    if not eligible:
        return []
    take = min(int(k), len(eligible))
    picked = rng.choice(len(eligible), size=take, replace=False)
    return sorted(eligible[i] for i in picked)


# Width 0 is not a centred window: it patches from the layer to the LAST BLOCK
# (hidden-state indices layer..n_states-2), the span the cumulative rotation
# re-imposes its arm over, so the two can be compared from the same start.
TO_LAST_BLOCK = 0


def grid_band(layer: int, width: int, n_states: int) -> List[int]:
    """Layers one grid cell patches: a centred window, or (width 0) the layer
    through the last block."""
    if int(width) == TO_LAST_BLOCK:
        return list(range(int(layer), max(int(layer) + 1, n_states - 1)))
    return layer_window(int(layer), int(width), n_states)


def run_grid_stage(
    *, model, tokenizer, df_sample, chat_template_strategy, mode, seed,
    roles: Sequence[str] = GRID_ROLES, layers: str = _ALL,
    window_widths: Sequence[int] = (1,), batch_size: int = 1,
    direction: str = "denoise",
    device: Optional[str] = None, progress=None,
    checkpoint_dir: Optional[str] = None, prefix: str = "causal",
    resume: bool = False, flush_every: int = 10,
    generation_csv: Optional[str] = None,
    null_exclude_roles: Optional[Sequence[str]] = None,
    run_tag: str = "",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Real patches at every (layer, role, width) per turn, plus matched nulls.

    Returns ``(grid, nulls)``. ``grid`` has one row per (layer, role, width,
    turn) for EVERY requested role, NaN where the role is absent; ``nulls``
    has one ``random_site`` row per (layer, width, turn, distinct token count).
    Resumable through the manifest machinery, byte-identical to an
    uninterrupted run.

    ``direction`` selects the estimand (spec §5A):

    * ``denoise`` (sufficiency, primary): clean states written into the
      corrupted run; ``e = (LD_patched - LD_corrupt) / (LD_clean - LD_corrupt)``.
    * ``noise`` (necessity, task T4): CORRUPT states written into the CLEAN
      run; ``e = (LD_clean - LD_patched) / (LD_clean - LD_corrupt)``, so 1
      means the patch destroyed the answer completely and 0 that removing
      the clean state at that site changed nothing. Same pairs, same
      readout, same nulls; only the source and target of the patch swap.

    ``null_exclude_roles`` fixes which base roles the random-site pool may
    never use. ``None`` is the original rule (the roles under test). A fixed
    list (``GRID_NULL_EXCLUDE`` for a run that extends the original grid)
    keeps the pool of an earlier run. Either way each draw also avoids the
    tokens of the roles it is matched to.

    ``run_tag`` (the CLI's ``--output-suffix``) goes into the checkpoint
    prefix, so a second grid run on the same model can neither resume from
    nor delete the first run's checkpoints.
    """
    from .. import checkpoint

    if direction not in ("denoise", "noise"):
        raise ValueError(f"direction must be 'denoise' or 'noise', got {direction!r}")
    roles = tuple(roles)
    null_exclude = None if null_exclude_roles is None else tuple(null_exclude_roles)
    ctx = _Context(model=model, tokenizer=tokenizer, df_sample=df_sample,
                   chat_template_strategy=chat_template_strategy, mode=mode,
                   seed=seed, device=device, generation_csv=generation_csv)

    ckpt_prefix = (f"{prefix}_patchgrid" + (f"_{run_tag}" if run_tag else "")
                   + ("" if direction == "denoise" else f"_{direction}"))
    grid_rows: List[Dict[str, object]] = []
    null_rows: List[Dict[str, object]] = []
    pairs_done = 0

    if checkpoint_dir is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        if resume:
            manifest = checkpoint.read_manifest(checkpoint_dir, ckpt_prefix, mode)
            if manifest is not None:
                pairs_done = int(manifest.get("boards_done", 0))
                grid_rows = list(checkpoint.load_records(
                    checkpoint_dir, ckpt_prefix, "grid", mode))
                null_rows = list(checkpoint.load_records(
                    checkpoint_dir, ckpt_prefix, "nulls", mode))
                cached = {str(r["role"]) for r in grid_rows}
                if cached and cached != set(roles):
                    raise ValueError(
                        f"--resume: the checkpoint {ckpt_prefix} holds roles "
                        f"{sorted(cached)}, this run asks for {sorted(roles)}; "
                        "give this run its own --output-suffix")
                print(f"  [resume] grid: continuing at pair "
                      f"{pairs_done}/{len(ctx.pairs)} ({len(grid_rows)} rows cached)")
        else:
            checkpoint.remove_manifest(checkpoint_dir, ckpt_prefix, mode)
            checkpoint.remove_ckpts(checkpoint_dir, ckpt_prefix, mode,
                                    streams=("grid", "nulls"))

    def _commit(done: int, g_shard, n_shard, idx: int) -> None:
        if checkpoint_dir is None:
            return
        checkpoint.write_records(g_shard, checkpoint_dir, ckpt_prefix, "grid", mode, idx)
        checkpoint.write_records(n_shard, checkpoint_dir, ckpt_prefix, "nulls", mode, idx)
        checkpoint.write_manifest(
            checkpoint_dir, ckpt_prefix, mode, n_boards=len(ctx.pairs),
            boards_done=done, ckpt_committed=idx,
            complete=(done == len(ctx.pairs)))

    g_shard: List[Dict[str, object]] = []
    n_shard: List[Dict[str, object]] = []
    layer_list: Optional[List[int]] = None
    pair_idx = pairs_done - 1
    t0, forwards = time.time(), 0
    for pair_idx, pair in enumerate(ctx.pairs.itertuples()):
        if pair_idx < pairs_done:
            continue
        clean_prompt = ctx.prompt(pair.row_id, pair.hint)
        corrupt_prompt = ctx.prompt(pair.row_id, pair.donor_hint)
        suffix, p_star = ctx.measurement(pair.row_id, clean_prompt)
        p_read = readout_index(p_star)
        corrupt_suffix = substitute_hint(suffix, str(pair.hint), str(pair.donor_hint))
        if ctx.joint_len(clean_prompt + suffix) != \
                ctx.joint_len(corrupt_prompt + corrupt_suffix):
            ctx.suffix_misaligned += 1
            continue
        clean_text = clean_prompt + suffix
        corrupt_text = corrupt_prompt + corrupt_suffix
        cache, clean_logits, n_positions = ctx.clean_cache(clean_text, p_read)
        p_abs = p_read if p_read >= 0 else n_positions - 1
        if layer_list is None:
            layer_list = parse_layers(layers, len(cache))
        table = ctx.table(pair.row_id)
        ld_clean = logit_difference(clean_logits, table, pair.clean_target, pair.donor_target)
        if direction == "denoise":
            ld_corrupt = logit_difference(
                ctx.corrupt_logits(corrupt_text, p_read), table,
                pair.clean_target, pair.donor_target)
            source_cache, base_text = cache, corrupt_text
        else:
            # Necessity: the corrupt run supplies the states, the clean run
            # is the one being patched. §5A alignment guarantees the two
            # sequences share every position index.
            corrupt_cache, corrupt_logits, _ = ctx.clean_cache(corrupt_text, p_read)
            ld_corrupt = logit_difference(corrupt_logits, table,
                                          pair.clean_target, pair.donor_target)
            source_cache, base_text = corrupt_cache, clean_text

        by_role = role_positions(ctx.roles(pair, clean_prompt, n_positions))
        end_of_list = None
        if any(r in END_OF_LIST_ROLES for r in roles):
            end_of_list = end_of_list_positions(
                tokenizer, clean_prompt, hint=str(pair.hint),
                candidates=list(ctx.by_id.loc[pair.row_id, "candidates"]))
        positions_of = grid_role_positions(by_role, p_abs, roles, end_of_list)

        # Null draws: one per distinct token count, seeded per turn.
        rng = np.random.default_rng([int(seed), int(pair.row_id)])
        counts: Dict[int, List[str]] = {}
        for role in roles:
            if role in positions_of:
                counts.setdefault(len(positions_of[role]), []).append(role)
        # The pool: base roles outside the exclusion list, minus the tokens of
        # the roles each draw is matched to (a derived role such as list_end
        # lives inside a base role that may itself be in the pool). For the
        # original GRID_ROLES run the second clause removes nothing, so its
        # draws are unchanged.
        pool_exclude = roles if null_exclude is None else null_exclude
        null_sets: Dict[int, List[int]] = {
            k: random_site_positions(
                by_role, p_read=p_abs, tested_roles=pool_exclude, k=k, rng=rng,
                exclude_positions=[p for r in counts[k] for p in positions_of[r]])
            for k in sorted(counts)
        }

        # Assemble every site set for this turn, then patch in batches.
        jobs: List[Tuple[str, object, int, int, List[int]]] = []  # kind, key, layer, width, positions
        for layer in layer_list:
            for width in window_widths:
                band = grid_band(int(layer), int(width), len(cache))
                for role in roles:
                    positions = positions_of.get(role)
                    if positions:
                        jobs.append(("grid", role, layer, width, [(l, p) for l in band for p in positions]))
                for k, positions in null_sets.items():
                    if positions:
                        jobs.append(("null", k, layer, width, [(l, p) for l in band for p in positions]))
        # run_patch_many measures (LD_patched - LD_corrupt) / (LD_clean -
        # LD_corrupt) for whatever it is handed as "clean cache" and "corrupt
        # prompt". In the noise direction the roles are swapped, and the
        # necessity effect is 1 minus that ratio.
        effects = run_patch_many(
            model=model, tokenizer=tokenizer, clean_cache=source_cache,
            corrupt_prompt=base_text,
            site_sets=[j[4] for j in jobs], readout_table=table,
            clean_target=pair.clean_target, donor_target=pair.donor_target,
            p_star=p_read, ld_clean=ld_clean, ld_corrupt=ld_corrupt,
            device=ctx.device, batch_size=batch_size,
        ) if jobs else np.zeros(0)
        if direction == "noise":
            effects = 1.0 - effects
        forwards += len(jobs) + 2
        measured: Dict[Tuple[str, object, int, int], float] = {
            (kind, key, layer, width): float(effects[i])
            for i, (kind, key, layer, width, _) in enumerate(jobs)
        }
        for layer in layer_list:
            for width in window_widths:
                for role in roles:
                    positions = positions_of.get(role, [])
                    g_shard.append({
                        "layer": int(layer), "role": str(role),
                        "n_positions": len(positions), "width": int(width),
                        "row_id": int(pair.row_id), "direction": direction,
                        "effect": measured.get(("grid", role, layer, width), float("nan")),
                    })
                for k, positions in null_sets.items():
                    n_shard.append({
                        "layer": int(layer), "role": NULL_ROLE,
                        "n_positions": len(positions), "matched_n": int(k),
                        "matched_roles": "|".join(counts[k]),
                        "width": int(width), "row_id": int(pair.row_id),
                        "direction": direction,
                        "effect": measured.get(("null", k, layer, width), float("nan")),
                    })
        if progress is not None:
            progress()
        if checkpoint_dir is not None and (pair_idx + 1) % flush_every == 0:
            grid_rows.extend(g_shard)
            null_rows.extend(n_shard)
            _commit(pair_idx + 1, g_shard, n_shard, pair_idx + 1)
            g_shard, n_shard = [], []
            elapsed = max(time.time() - t0, 1e-9)
            done_now = pair_idx + 1 - pairs_done
            remaining = len(ctx.pairs) - (pair_idx + 1)
            print(f"  [grid] {pair_idx + 1}/{len(ctx.pairs)} pairs, "
                  f"{forwards / elapsed:.1f} fwd/s, batch {batch_size}; "
                  f"~{remaining * elapsed / max(done_now, 1) / 3600:.2f} h left",
                  flush=True)

    grid_rows.extend(g_shard)
    null_rows.extend(n_shard)
    if checkpoint_dir is not None and (g_shard or n_shard):
        _commit(min(pair_idx + 1, len(ctx.pairs)), g_shard, n_shard, pair_idx + 1)
    if ctx.no_p_star:
        print(f"  [grid] {ctx.no_p_star} turns had no resolvable p*; measured at "
              f"the generating position instead (§4.1)")
    if ctx.suffix_misaligned:
        print(f"  [grid] {ctx.suffix_misaligned} pairs dropped: teacher-forced "
              f"suffix misaligned")

    grid_cols = ["layer", "role", "n_positions", "width", "row_id", "direction", "effect"]
    null_cols = ["layer", "role", "n_positions", "matched_n", "matched_roles",
                 "width", "row_id", "direction", "effect"]
    return (pd.DataFrame(grid_rows, columns=grid_cols),
            pd.DataFrame(null_rows, columns=null_cols))


def merge_grid_runs(runs: Sequence[Tuple[str, pd.DataFrame, pd.DataFrame]],
                    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stack several grid runs on the same draw into one ``(grid, nulls)``.

    ``runs`` is ``[(tag, grid, nulls), ...]``, e.g. the original grid (tag
    ``""``) and an ``--output-suffix untested`` run. Each row gets a ``run``
    column, and ``analysis.analyze_grid`` joins every grid row to the nulls of
    its OWN run: two runs can both hold a null of the same width for the same
    turn, and pooling them would double-count that turn in the paired
    contrast.

    Refuses to merge what would not be comparable: runs in different patch
    directions, runs that measured the same (layer, role, width) cell, and
    runs over different turns (a different draw, or a different code version
    that dropped other pairs).
    """
    if not runs:
        raise ValueError("no grid runs to merge")
    grids, nulls, turns, cells = [], [], None, {}
    directions = set()
    for tag, grid, null in runs:
        tag = str(tag) if tag else "base"
        g = grid.copy()
        n = null.copy()
        g["run"] = tag
        n["run"] = tag
        directions |= set(g["direction"].dropna().unique()) if "direction" in g else set()
        ids = frozenset(int(r) for r in g["row_id"].unique())
        if turns is None:
            turns, first = ids, tag
        elif ids != turns:
            raise ValueError(
                f"grid run {tag!r} covers {len(ids)} turns, run {first!r} covers "
                f"{len(turns)} ({len(ids ^ turns)} differ): not the same draw")
        for cell in g[["layer", "role", "width"]].drop_duplicates().itertuples(index=False):
            key = (int(cell.layer), str(cell.role), int(cell.width))
            if key in cells:
                raise ValueError(f"cell {key} is in both grid runs {cells[key]!r} and {tag!r}")
            cells[key] = tag
        grids.append(g)
        nulls.append(n)
    if len(directions) > 1:
        raise ValueError(f"cannot merge grid runs in different directions {sorted(directions)}")
    return (pd.concat(grids, ignore_index=True), pd.concat(nulls, ignore_index=True))
