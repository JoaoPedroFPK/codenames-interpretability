"""Confirmatory stage logic: scan, patch, steer (causal_spec.md §5, §10).

Split out of ``runner`` so each stage is testable against a tiny model without
argparse or a Drive mount. The stages compose the tested primitives and own no
methodology of their own; every threshold and rule lives in the spec.

Stage 1 (scan) is a SCREEN and carries no inferential claim (§3.4). Stage 2
(patch) is what evidence rests on, and it is the ~94% of the compute budget
that must be resumable.
"""

import os
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..data import GIVER_COLS, extract_giver_features
from ..lens.readout import build_token_table, score_candidates
from ..prompts import build_prompt
from .attribution import attribution_scan, top_sites
from .basis import ROLES, collapse_grid, role_of_each_token, role_positions, span_positions
from .geometry import (
    cosine_to,
    displacement_matched_rotation,
    equalise_cosines,
    swap_cosines,
    promote_cosine,
)
from .metrics import logit_difference
from .pairs import build_pair_table, substitute_hint
from .patch import all_sites, layer_window, run_patch
from .positions import readout_index
from .steer import (
    direction_diff_of_means,
    direction_from_unembedding,
    random_direction,
    shuffled_label_direction,
    steer_generate,
)

STEER_ARMS = ("primary", "random_direction", "shuffled_label", "counterfactual_target")

# T3d (causal_spec.md §5C). `equalise` is primary; the other three are the
# controls without which "removing the proximity changed the answer" cannot be
# told apart from "perturbing the states changed the answer".
EQUALISE_ARMS = ("equalise", "hold_target", "swap", "displacement")

# The unrelated-word control (added 2026-12-24 after review): every candidate
# moved as far as equalise moves it, toward (or away from) a real but unrelated
# clue word, with the hint cosines left unchanged. Three words per turn, so the
# control does not hang on one choice; its effect is read as their mean.
N_UNRELATED = 3
UNRELATED_ARMS = tuple(f"unrelated_{k}" for k in range(N_UNRELATED))

# Added 2026-12-26 after review, with their reading rules written first
# (paper repo, prereg/2026-12-26_answer_readout_and_promotion.md).
# ``promote`` makes the counterfactual word the closest candidate and leaves
# the others alone (does creating a cosine advantage pull the answer toward a
# word?); ``promote_control`` moves that word as far toward the first unrelated
# word, its hint cosine unchanged. ``overwrite`` replaces every candidate token
# by its state in the corrupted run: the scale the geometric arms are set
# beside, now in the same run and with the same readout.
PROMOTE_ARMS = ("promote", "promote_control")
# ``noop`` is equalising with strength 0 through the same code path: the noise
# floor of a readout (added 2026-12-28, prereg addendum of that date).
ALL_EQUALISE_ARMS = EQUALISE_ARMS + UNRELATED_ARMS + PROMOTE_ARMS + ("overwrite", "noop")


def _is_unrelated(arm: str) -> bool:
    return arm.startswith("unrelated_")


def _primary_of(arm: str) -> Optional[str]:
    """The arm whose per-candidate distances a matched control reproduces."""
    if arm == "displacement" or _is_unrelated(arm):
        return "equalise"
    if arm == "promote_control":
        return "promote"
    return None


def _unrelated_index(arm: str) -> Optional[int]:
    """Which unrelated word gives the arm its direction, if it uses one."""
    if _is_unrelated(arm):
        return int(arm.rsplit("_", 1)[1])
    return 0 if arm == "promote_control" else None


def unrelated_hints(df_sample: pd.DataFrame, row_id: int, *, exclude: Sequence[str],
                    board: Sequence[str], k: int = N_UNRELATED, seed: int = 2026) -> List[str]:
    """``k`` hints from OTHER turns of the sample that match nothing on this board.

    Excluded: this turn's hint and its donor hint (``exclude``) and any hint
    equal to, containing or contained in a board word, case-insensitively, so
    the control word carries no link to the target or to the donor's target.
    The draw is seeded per turn, so the same turn gets the same words in every
    run and in either BOS variant.
    """
    words = [w.lower() for w in board]
    banned = {str(x).lower() for x in exclude}
    pool = sorted({str(h) for h in df_sample["output"].astype(str)
                   if str(h).lower() not in banned
                   and not any(w in str(h).lower() or str(h).lower() in w for w in words)})
    if len(pool) < k:
        return pool
    rng = np.random.default_rng([int(seed), int(row_id)])
    return [pool[i] for i in rng.choice(len(pool), size=k, replace=False)]


class _Context:
    """Prompts, pairs and per-pair caches shared by every stage."""

    def __init__(self, *, model, tokenizer, df_sample, chat_template_strategy,
                 mode, seed, device=None, generation_csv=None):
        import torch

        self.torch = torch
        self.model = model
        self.tokenizer = tokenizer
        self.mode_flag = mode == "with_social"
        self.strategy = chat_template_strategy
        self.seed = seed
        self.device = device or str(next(model.parameters()).device)
        self.by_id = df_sample.set_index("row_id")
        self.generations = self._load_generations(generation_csv)
        self.no_p_star = 0
        self.suffix_misaligned = 0

        hint_tokens = {
            int(r.row_id): len(tokenizer.encode(str(r.output), add_special_tokens=False))
            for r in df_sample.itertuples()
        }
        self.pairs = build_pair_table(
            df_sample, hint_tokens, seed=seed, match_length=True,
            prompt_length_fn=self.prompt_len,
        )

    @staticmethod
    def _load_generations(path):
        if not path:
            return None
        frame = pd.read_csv(path)
        return frame.set_index("row_id") if "row_id" in frame.columns else None

    def measurement(self, row_id: int, clean_prompt: str):
        """``(scored_suffix, p_star)`` for this turn under §4.1.

        The primary measurement position is the **answer position** ``p*``, not
        the generating position: on Mistral only 13.0% of turns emit the answer
        word first, so for the other 87% the final prompt token precedes 10+
        scaffolding tokens and reads a token the model is not about to emit.
        Because that deficit is model-specific (Qwen 91.5%), measuring at the
        generating position would confound RQ3's cross-architecture comparison
        with response format -- the error v3 exists to correct.

        Following §12.3, the turn's own recorded generation is teacher-forced
        onto the sequence, so the corrupted and patched runs each cost one
        forward pass rather than a generation. §5A length-matches the clean and
        donor prompts, so appending the *clean* generation to both leaves ``p*``
        at the same index in either run.

        Returns ``("", -1)`` when no generation is available, which falls back
        to the generating position -- correct for the calibration channel and
        for models with no recorded generations (the random-init null).
        """
        from .positions import answer_position

        if self.generations is None or row_id not in self.generations.index:
            return "", -1
        row = self.generations.loc[row_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        text, word = row.get("generated_text"), row.get("generated_word")
        if not isinstance(text, str) or not isinstance(word, str):
            self.no_p_star += 1
            return "", -1
        position = answer_position(self.tokenizer, clean_prompt, text, word)
        if position is None:
            self.no_p_star += 1
            return "", -1
        return text, int(position)

    def prompt(self, row_id: int, hint: str) -> str:
        row = self.by_id.loc[row_id]
        text, _ = build_prompt(
            hint=str(hint), candidates=list(row["candidates"]),
            giver_features=(extract_giver_features(row, GIVER_COLS)
                            if self.mode_flag else {}),
            use_social_context=self.mode_flag, tokenizer=self.tokenizer,
            chat_template_strategy=self.strategy,
        )
        return text

    def prompt_len(self, row_id: int, hint: str) -> int:
        return len(self.tokenizer.encode(self.prompt(row_id, hint),
                                         add_special_tokens=False))

    def joint_len(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def table(self, row_id: int) -> Dict[str, List[int]]:
        return build_token_table(self.tokenizer, list(self.by_id.loc[row_id, "candidates"]))

    def roles(self, pair, prompt: str, n_positions: int) -> np.ndarray:
        """Per-token role vector for this pair's clean prompt (basis.py).

        The corrupted prompt shares the role layout: §5A guarantees the two
        tokenise to the same length, and the donor hint occupies the same span.
        """
        return role_of_each_token(
            self.tokenizer, prompt, hint=str(pair.hint),
            candidates=list(self.by_id.loc[pair.row_id, "candidates"]),
            clean_target=str(pair.clean_target),
            donor_target=str(pair.donor_target),
            n_positions=n_positions,
        )

    def clean_cache(self, text: str, p_star: int = -1):
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs, output_hidden_states=True)
        cache = [h.detach().clone() for h in out.hidden_states]
        logits = out.logits[0, p_star].detach().float().cpu().numpy()
        return cache, logits, int(inputs["input_ids"].shape[1])

    def corrupt_logits(self, text: str, p_star: int = -1) -> np.ndarray:
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs)
        return out.logits[0, p_star].detach().float().cpu().numpy()

    def recorded_answer(self, row_id: int) -> str:
        """The word the model named in the main generation run, or ''."""
        if self.generations is None or row_id not in self.generations.index:
            return ""
        row = self.generations.loc[row_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        word = row.get("generated_word")
        return word if isinstance(word, str) else ""


def run_scan_stage(
    *, model, tokenizer, df_sample, chat_template_strategy, mode, seed,
    top_k: int = 200, per_layer: bool = False, device: Optional[str] = None,
    generation_csv: Optional[str] = None,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Attribution screen over the grid; returns the mean grid and ranked loci.

    The grid is aggregated on the **role basis** (``basis.py``), not on absolute
    token index. Prompts vary in token length across turns, so position ``p``
    names a different thing in every turn and a mean over absolute indices is
    not an aggregate of anything; on the first real run it did not even have a
    consistent shape. Each turn's ``(layer, position)`` grid is collapsed to
    ``(layer, role)`` and averaged across turns, skipping roles a turn lacks.

    SCREENING ONLY (§3.4): the returned loci carry no inferential claim and
    every one of them is confirmed with a real patch in stage 2.
    """
    ctx = _Context(model=model, tokenizer=tokenizer, df_sample=df_sample,
                   chat_template_strategy=chat_template_strategy, mode=mode,
                   seed=seed, device=device, generation_csv=generation_csv)

    collapsed: List[np.ndarray] = []
    for pair in ctx.pairs.itertuples():
        clean_prompt = ctx.prompt(pair.row_id, pair.hint)
        corrupt_prompt = ctx.prompt(pair.row_id, pair.donor_hint)
        suffix, p_star = ctx.measurement(pair.row_id, clean_prompt)
        # Readouts sit at p*-1, the position that EMITS the answer token —
        # reading at p* itself conditions on the answer already being present
        # (positions.readout_index; corrected 2026-07-30).
        p_read = readout_index(p_star)
        # Counterfactual scaffold (amendment (l)): the corrupted run must not
        # re-inject the clean hint through the teacher-forced generation.
        corrupt_suffix = substitute_hint(suffix, str(pair.hint),
                                         str(pair.donor_hint))
        if ctx.joint_len(clean_prompt + suffix) != \
                ctx.joint_len(corrupt_prompt + corrupt_suffix):
            ctx.suffix_misaligned += 1
            continue
        cache, _, n_positions = ctx.clean_cache(clean_prompt + suffix, p_read)
        grid = attribution_scan(
            model=model, tokenizer=tokenizer, clean_cache=cache,
            corrupt_prompt=corrupt_prompt + corrupt_suffix,
            readout_table=ctx.table(pair.row_id),
            clean_target=pair.clean_target, donor_target=pair.donor_target,
            p_star=p_read, device=ctx.device,
        )
        collapsed.append(collapse_grid(grid, ctx.roles(pair, clean_prompt, n_positions)))

    if ctx.no_p_star:
        print(f"  [scan] {ctx.no_p_star} turns had no resolvable p*; "
              f"measured at the generating position instead (§4.1)")

    if not collapsed:
        raise ValueError("no aligned pairs; cannot run the attribution scan")

    stack = np.stack(collapsed)
    # A role absent from EVERY turn makes nanmean warn about an empty slice.
    # That is the defined outcome (the role stays NaN, see collapse_grid), not
    # a numerical problem, and on a real run the warning would repeat per call.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_grid = np.nanmean(stack, axis=0)
    # A role absent from every turn stays out of the ranking rather than
    # ranking as an exact zero, which would read as a measured null effect.
    ranked = np.nan_to_num(mean_grid, nan=0.0)

    if per_layer:
        # One locus per layer: the strongest role at each depth. This is what
        # yields a causal-effect CURVE over depth (RQ1 / the triangulation
        # figure) rather than a scatter of globally-strongest cells, which can
        # all sit at one depth.
        sites = [(int(layer), int(np.argmax(np.abs(ranked[layer]))))
                 for layer in range(ranked.shape[0])]
    else:
        sites = top_sites(ranked, k=top_k)
    loci = pd.DataFrame(
        [{"layer": l, "role": ROLES[r], "score": float(mean_grid[l, r]),
          "n_turns": int(np.isfinite(stack[:, l, r]).sum())}
         for l, r in sites]
    )
    return mean_grid, loci


def run_patch_stage(
    *, model, tokenizer, df_sample, chat_template_strategy, mode, seed,
    loci: pd.DataFrame, window_widths: Sequence[int] = (1, 3, 5),
    device: Optional[str] = None, progress=None,
    checkpoint_dir: Optional[str] = None, prefix: str = "causal",
    resume: bool = False, flush_every: int = 25,
    stop_after_pairs: Optional[int] = None,
    generation_csv: Optional[str] = None,
) -> pd.DataFrame:
    """Real patches on the candidate loci; one row per (locus, width, turn).

    This is the evidence stage and ~94% of the compute budget, so it is
    resumable through the same manifest machinery as the main extraction loop.
    Pairs are processed in a fixed order and each pair's rows depend only on
    that pair, so resuming and appending is byte-identical to an uninterrupted
    run -- the project's standing rule for ``--resume``.

    Effects that cannot be computed are recorded as NaN rather than dropped, so
    downstream counts stay honest.

    ``stop_after_pairs`` exists to exercise the interrupt path in tests.
    """
    from .. import checkpoint
    ctx = _Context(model=model, tokenizer=tokenizer, df_sample=df_sample,
                   chat_template_strategy=chat_template_strategy, mode=mode,
                   seed=seed, device=device, generation_csv=generation_csv)

    ckpt_prefix = f"{prefix}_patch"
    rows: List[Dict[str, object]] = []
    pairs_done = 0

    if checkpoint_dir is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        if resume:
            manifest = checkpoint.read_manifest(checkpoint_dir, ckpt_prefix, mode)
            if manifest is not None:
                pairs_done = int(manifest.get("boards_done", 0))
                rows = list(checkpoint.load_records(
                    checkpoint_dir, ckpt_prefix, "patch", mode))
                print(f"  [resume] patch: continuing at pair "
                      f"{pairs_done}/{len(ctx.pairs)} ({len(rows)} rows cached)")
        else:
            checkpoint.remove_manifest(checkpoint_dir, ckpt_prefix, mode)
            checkpoint.remove_ckpts(checkpoint_dir, ckpt_prefix, mode,
                                    streams=("patch",))

    def _commit(done: int, shard: List[Dict[str, object]], idx: int) -> None:
        if checkpoint_dir is None:
            return
        checkpoint.write_records(shard, checkpoint_dir, ckpt_prefix,
                                 "patch", mode, idx)
        checkpoint.write_manifest(
            checkpoint_dir, ckpt_prefix, mode, n_boards=len(ctx.pairs),
            boards_done=done, ckpt_committed=idx,
            complete=(done == len(ctx.pairs)))

    shard: List[Dict[str, object]] = []
    for pair_idx, pair in enumerate(ctx.pairs.itertuples()):
        if pair_idx < pairs_done:
            continue
        if stop_after_pairs is not None and pair_idx >= pairs_done + stop_after_pairs:
            break
        clean_prompt = ctx.prompt(pair.row_id, pair.hint)
        corrupt_prompt = ctx.prompt(pair.row_id, pair.donor_hint)
        # Teacher-force the clean generation onto both runs so the readout sits
        # at the answer position p* rather than the generating position (§4.1,
        # §12.3). §5A length-matches the two prompts, so p* is the same index
        # in the clean and corrupted sequences.
        suffix, p_star = ctx.measurement(pair.row_id, clean_prompt)
        # p*-1 emits the answer token; p* already contains it (readout_index).
        p_read = readout_index(p_star)
        # Counterfactual scaffold (amendment (l)); see run_scan_stage.
        corrupt_suffix = substitute_hint(suffix, str(pair.hint),
                                         str(pair.donor_hint))
        if ctx.joint_len(clean_prompt + suffix) != \
                ctx.joint_len(corrupt_prompt + corrupt_suffix):
            ctx.suffix_misaligned += 1
            continue
        cache, clean_logits, n_positions = ctx.clean_cache(clean_prompt + suffix, p_read)
        table = ctx.table(pair.row_id)

        ld_clean = logit_difference(clean_logits, table,
                                    pair.clean_target, pair.donor_target)
        ld_corrupt = logit_difference(
            ctx.corrupt_logits(corrupt_prompt + corrupt_suffix, p_read), table,
            pair.clean_target, pair.donor_target)
        shared = dict(
            model=model, tokenizer=tokenizer, clean_cache=cache,
            corrupt_prompt=corrupt_prompt + corrupt_suffix, readout_table=table,
            clean_target=pair.clean_target, donor_target=pair.donor_target,
            p_star=p_read, device=ctx.device,
            ld_clean=ld_clean, ld_corrupt=ld_corrupt,
        )

        # A locus names a (layer, role); the role resolves to THIS turn's own
        # token indices. That is what makes the intervention statable across
        # turns -- "patch the clean hint span at layer 5" has a sufficiency
        # reading, "patch position 47" does not.
        by_role = role_positions(ctx.roles(pair, clean_prompt, n_positions))

        for locus in loci.itertuples():
            positions = by_role.get(str(locus.role))
            if not positions:
                # Role absent from this turn: recorded as NaN, not dropped, so
                # downstream counts stay honest about coverage.
                for width in window_widths:
                    shard.append({
                        "layer": int(locus.layer), "role": str(locus.role),
                        "n_positions": 0, "width": int(width),
                        "row_id": int(pair.row_id), "effect": float("nan"),
                    })
                continue
            for width in window_widths:
                band = layer_window(int(locus.layer), int(width), len(cache))
                sites = [(l, p) for l in band for p in positions]
                shard.append({
                    "layer": int(locus.layer), "role": str(locus.role),
                    "n_positions": len(positions), "width": int(width),
                    "row_id": int(pair.row_id),
                    "effect": run_patch(sites=sites, **shared),
                })
        if progress is not None:
            progress()

        if checkpoint_dir is not None and (pair_idx + 1) % flush_every == 0:
            rows.extend(shard)
            _commit(pair_idx + 1, shard, pair_idx + 1)
            shard = []

    rows.extend(shard)
    if checkpoint_dir is not None and shard:
        _commit(min(pair_idx + 1, len(ctx.pairs)), shard, pair_idx + 1)

    return pd.DataFrame(rows)


def run_steer_stage(
    *, model, tokenizer, df_sample, chat_template_strategy, mode, seed,
    layer: int, alphas: Sequence[float], sites: str = "from_hint",
    max_new_tokens: int = 24, device: Optional[str] = None,
) -> pd.DataFrame:
    """Dose-response over the four pre-registered arms (§3.3.5-8, §5B).

    ``primary`` is the label-free unembedding direction; the other three are
    the controls without which a steering result cannot be claimed.
    """
    ctx = _Context(model=model, tokenizer=tokenizer, df_sample=df_sample,
                  chat_template_strategy=chat_template_strategy, mode=mode,
                  seed=seed, device=device)

    unembed = model.get_output_embeddings().weight.detach().float().cpu().numpy()
    hidden_dim = unembed.shape[1]
    rng = np.random.default_rng(seed)
    states = rng.normal(size=(8, hidden_dim))
    labels = np.array([True] * 4 + [False] * 4)

    # Every arm is rescaled to the SAME norm-relative magnitude (spec §5B):
    # alpha multiplies the median residual norm at the injection layer. Raw
    # unembedding rows and difference-of-means vectors have unrelated scales,
    # so without this the arms are not comparable to each other or across
    # models - which is what made Qwen look inert.
    def _rescale(vec: np.ndarray, scale: float) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        return vec if norm == 0 else (vec / norm * scale).astype(np.float32)

    rows: List[Dict[str, object]] = []
    for pair in ctx.pairs.itertuples():
        prompt = ctx.prompt(pair.row_id, pair.hint)
        table = ctx.table(pair.row_id)
        clean_ids = table.get(pair.clean_target) or []
        donor_ids = table.get(pair.donor_target) or []
        if not clean_ids or not donor_ids:
            continue

        cache, _, _ = ctx.clean_cache(prompt)
        scale = (float(cache[layer][0].norm(dim=-1).median())
                 if layer < len(cache) else 1.0)
        directions = {
            "primary": _rescale(direction_from_unembedding(unembed, clean_ids), scale),
            "random_direction": random_direction(hidden_dim, norm=scale, seed=seed),
            "shuffled_label": _rescale(
                shuffled_label_direction(states, labels, seed=seed), scale),
            # Specificity control: aim at the DONOR's word instead (§3.3.8).
            "counterfactual_target": _rescale(
                direction_from_unembedding(unembed, donor_ids), scale),
        }

        baseline = steer_generate(
            model=model, tokenizer=tokenizer, prompt=prompt, layer=layer,
            direction=np.zeros(hidden_dim, dtype=np.float32), alpha=0.0,
            sites=sites, max_new_tokens=max_new_tokens, device=ctx.device,
        )
        for arm in STEER_ARMS:
            for alpha in alphas:
                text = steer_generate(
                    model=model, tokenizer=tokenizer, prompt=prompt, layer=layer,
                    direction=directions[arm], alpha=float(alpha), sites=sites,
                    max_new_tokens=max_new_tokens, device=ctx.device,
                )
                lowered = text.lower()
                rows.append({
                    "arm": arm, "alpha": float(alpha), "layer": int(layer),
                    "residual_scale": scale,
                    "row_id": int(pair.row_id), "generated": text,
                    "changed": text != baseline,
                    "hit_clean_target": pair.clean_target.lower() in lowered,
                    "hit_donor_target": pair.donor_target.lower() in lowered,
                    "parsed": bool(text.strip()),
                })
    return pd.DataFrame(rows)


def _pooled_spans(hidden, spans: Dict[str, Tuple[int, int]]):
    """Mean-pooled state per named span, matching what g(l) measures."""
    return {name: hidden[lo:hi].mean(0).double().cpu().numpy()
            for name, (lo, hi) in spans.items() if hi > lo}


def _rotated_sites(hidden, spans, new_vectors):
    """``(positions, values)`` writing each span's rotation back token by token.

    The transform is defined on the span's mean-pooled vector, because that is
    the vector the geometric readout ranks. Applying the same displacement to
    every token of the span moves the mean by exactly that displacement and
    leaves the within-span structure alone, which is the minimal edit with the
    intended effect on g(l).
    """
    import torch

    positions, values = [], []
    for name, (lo, hi) in spans.items():
        if name not in new_vectors or hi <= lo:
            continue
        before = hidden[lo:hi].mean(0).double()
        delta = torch.as_tensor(new_vectors[name], dtype=torch.float64,
                                device=hidden.device) - before
        for position in range(lo, hi):
            positions.append(position)
            values.append(hidden[position].double() + delta)
    return positions, values


def run_equalise_stage(
    *, model, tokenizer, df_sample, chat_template_strategy, mode, seed,
    layers: Sequence[int], alphas: Sequence[float] = (1.0,),
    device: Optional[str] = None, generation_csv: Optional[str] = None,
    cumulative: bool = False, batch_arms: bool = True,
    arms: Sequence[str] = EQUALISE_ARMS, max_turns: Optional[int] = None,
    skip_turns: int = 0,
    generate_tokens: int = 0, split_rows: Optional[List[Dict[str, object]]] = None,
    checkpoint_dir: Optional[str] = None, prefix: str = "causal",
    resume: bool = False, flush_every: int = 25,
    stop_after_pairs: Optional[int] = None,
) -> pd.DataFrame:
    """Rotate the candidate states until the hint points at none of them (§5C).

    The paper's causal tier patches states; this stage intervenes on the
    *geometry* the paper is about. At each requested layer every candidate span
    is rotated so that all hint-to-candidate cosines are equal, the hint itself
    is left alone, and the answer is read at ``p_read`` exactly as in the
    patching grid, so the two live on the same axis.

    Four arms per (layer, alpha), in the order that makes the result readable:

    ``equalise``      the primary intervention, the target's advantage removed;
    ``hold_target``   everything *except* the target flattened, so the target
                      keeps its advantage — a specificity control that should
                      behave like the clean run;
    ``swap``          the target's and the donor's angles exchanged, which
                      predicts *which* word the answer should move to;
    ``displacement``  every candidate moved exactly as far as the primary arm
                      moved it, in a direction that leaves every hint-relative
                      cosine unchanged — the control that separates the
                      geometry from the size of the perturbation.

    Per-turn ``ld_clean``, ``ld_corrupt`` and ``ld_intervened`` are all stored,
    so the effect can be estimated as a ratio of sums rather than only as a mean
    of per-turn ratios.

    ``cumulative=True`` answers the objection that a one-layer rotation is
    read around: positions downstream of the candidates (question, scaffold,
    ``p_read``) have already attended to the UNROTATED candidates at every
    layer below ``l``. Each requested layer becomes a start layer and the arm
    is re-imposed at every block output from ``l`` to the last block, each
    time on the states as they arrive (already modified upstream); ``--layers
    0`` is then the intervention at every layer at once. ``layer_last`` names
    the last hooked index. The ``cos_*_after`` columns stay the start
    layer's.

    Every row also carries the persistence columns of ``_persistence``: the
    hint-to-candidate geometry at l+1, l+2, l+4 and the top state in the
    intervened run, beside the clean run's at the same depth, so a single-layer
    run shows whether the equalised cosines stay equalised.

    ``batch_arms=True`` (default) runs the four arms of one (turn, layer,
    alpha) as ONE forward pass, batch row r carrying arm r; the inputs are the
    same tokens so no padding is involved, and every hook writes only its own
    row. ``False`` runs one forward per arm, the reference the batched path is
    tested against.

    ``arms`` selects arms from ``ALL_EQUALISE_ARMS``; ``unrelated_0..2`` are
    the unrelated-word control (see ``unrelated_hints`` and
    ``displacement_matched_rotation(direction=...)``). Each needs one extra
    forward per turn, of this turn's prompt with the unrelated word as the hint,
    for the word's state at every layer. In the cumulative mode the matched
    arms replay equalise's per-layer distances, so ``equalise`` must be among
    the arms whenever ``displacement`` or an unrelated arm is.
    ``max_turns`` keeps the first N pairs of the draw (a subset of the same
    turns, for the BOS check).

    ``promote``/``promote_control`` and ``overwrite`` are described at
    ``PROMOTE_ARMS``. Every teacher-forced row carries the score of EVERY
    candidate at ``p_read`` (``cand_words``, ``cand_logits``, with the clean
    and corrupted runs' in ``cand_logits_clean``/``_corrupt``), the turn's
    ``targets`` and the ``recorded_answer``, so an intervention can be read on
    the model's own top candidate and not only on the labelled target.

    ``split_rows``, when a list, receives one row per (turn, layer) from
    ``subspace.split_rows``: the closest word in the full state, inside the
    span of the candidates' unembedding directions, and outside it.

    ``generate_tokens > 0`` is the generation-accuracy readout: instead of one
    teacher-forced forward, each arm's row is greedily decoded from the prompt
    (no recorded suffix) for that many tokens with the arm's hooks active on the
    prompt pass (the decode steps read the intervened cache), and the first
    board word is parsed as in the main generation run. One unhooked
    ``clean`` row per turn (layer -1) gives the baseline answer. These rows
    carry ``generated_text``, ``generated_word``, ``correct`` (a target),
    ``same_as_clean``; ``ld_intervened`` and the persistence columns are NaN.

    ``checkpoint_dir`` makes the run resumable the way ``run_patch_stage`` is:
    every ``flush_every`` turns the new rows (and split rows) are committed
    under ``prefix``, and ``resume=True`` continues after the last committed
    turn. Each turn's rows depend only on that turn, so a resumed run equals
    an uninterrupted one. A resume whose settings differ from the interrupted
    run's is refused. ``stop_after_pairs`` exercises the interrupt in tests.
    """
    import torch

    arms = tuple(arms)
    unknown = [a for a in arms if a not in ALL_EQUALISE_ARMS]
    if unknown:
        raise ValueError(f"unknown equalise arms {unknown}")
    missing = sorted({_primary_of(a) for a in arms if _primary_of(a)} - set(arms))
    if cumulative and missing:
        raise ValueError(f"the cumulative matched controls replay {missing}: include them")
    # Primary arms first, so in the cumulative mode they record before the replays.
    arms = tuple(sorted(arms, key=lambda a: (_primary_of(a) is not None,
                                             ALL_EQUALISE_ARMS.index(a))))

    from .patch import _decoder_layers, module_for_layer

    ctx = _Context(model=model, tokenizer=tokenizer, df_sample=df_sample,
                   chat_template_strategy=chat_template_strategy, mode=mode,
                   seed=seed, device=device, generation_csv=generation_csv)
    decoder_layers = _decoder_layers(model)

    rows: List[Dict[str, object]] = []
    pairs = ctx.pairs.iloc[int(skip_turns):]      # extend a run made with max_turns
    pairs = pairs if max_turns is None else pairs.head(int(max_turns))
    ckpt = _EqualiseCheckpoint(
        checkpoint_dir, prefix, mode, n_pairs=len(pairs), split=split_rows,
        signature={"layers": [int(x) for x in layers], "alphas": [float(a) for a in alphas],
                   "arms": list(arms), "cumulative": bool(cumulative),
                   "generate_tokens": int(generate_tokens), "seed": int(seed),
                   "n_pairs": int(len(pairs)), "skip_turns": int(skip_turns),
                   "split": split_rows is not None})
    pairs_done = ckpt.start(rows, resume=resume)
    for pair_idx, pair in enumerate(pairs.itertuples()):
        if pair_idx < pairs_done:
            continue
        if pair_idx > pairs_done and (pair_idx - pairs_done) % flush_every == 0:
            ckpt.commit(rows, pair_idx)
        if stop_after_pairs is not None and pair_idx >= stop_after_pairs:
            break
        clean_prompt = ctx.prompt(pair.row_id, pair.hint)
        corrupt_prompt = ctx.prompt(pair.row_id, pair.donor_hint)
        suffix, p_star = ctx.measurement(pair.row_id, clean_prompt)
        p_read = readout_index(p_star)
        # The corrupted run must not see the clean hint again through the
        # forced answer text (pairs.substitute_hint), as in the patching stages.
        # Until 2026-12-28 this stage forced the clean text unchanged, which
        # only matters where the answer text quotes the hint (Mistral).
        corrupt_suffix = substitute_hint(suffix, str(pair.hint), str(pair.donor_hint))
        if ctx.joint_len(clean_prompt + suffix) != \
                ctx.joint_len(corrupt_prompt + corrupt_suffix):
            ctx.suffix_misaligned += 1
            continue
        clean_text = clean_prompt + suffix
        corrupt_text = corrupt_prompt + corrupt_suffix

        table = ctx.table(pair.row_id)
        board = list(ctx.by_id.loc[pair.row_id, "candidates"])
        cache, clean_logits, n_positions = ctx.clean_cache(clean_text, p_read)
        ld_clean = logit_difference(clean_logits, table, str(pair.clean_target),
                                    str(pair.donor_target))
        corrupt_cache = None
        if "overwrite" in arms:
            corrupt_cache, corrupt_logits, _ = ctx.clean_cache(corrupt_text, p_read)
        else:
            corrupt_logits = ctx.corrupt_logits(corrupt_text, p_read)
        ld_corrupt = logit_difference(corrupt_logits, table,
                                      str(pair.clean_target), str(pair.donor_target))

        def _scores(logits):
            scores = score_candidates(np.asarray(logits), table)
            return [float(scores.get(w, np.nan)) for w in board]

        readout = {"cand_words": board, "cand_logits_clean": _scores(clean_logits),
                   "cand_logits_corrupt": _scores(corrupt_logits),
                   "targets": [str(w) for w in ctx.by_id.loc[pair.row_id, "targets"]],
                   "target": str(pair.clean_target),
                   "counterfactual_word": str(pair.donor_target),
                   "recorded_answer": ctx.recorded_answer(pair.row_id)}

        spans = span_positions(tokenizer, clean_prompt, hint=str(pair.hint),
                               candidates=list(ctx.by_id.loc[pair.row_id, "candidates"]))
        hint_span = spans.pop("hint", None)
        spans = {w: (lo, hi) for w, (lo, hi) in spans.items() if hi <= n_positions}
        if hint_span is None or len(spans) < 2:
            continue
        if split_rows is not None:
            from .subspace import split_rows as _split
            split_rows.extend(_split(model, cache, hint_span, spans, table,
                                     row_id=int(pair.row_id), seed=seed))

        inputs = tokenizer(clean_text, return_tensors="pt").to(ctx.device)
        target, donor = str(pair.clean_target), str(pair.donor_target)
        top = len(cache) - 1
        targets = {str(w) for w in ctx.by_id.loc[pair.row_id, "targets"]}
        # The unrelated words' hint-span states at every layer, from real runs
        # of this prompt with each word in the hint's place.
        unrel_words: List[str] = []
        unrel_states: List[Optional[List[np.ndarray]]] = []
        wanted_words = {_unrelated_index(a) for a in arms} - {None}
        if wanted_words:
            unrel_words = unrelated_hints(ctx.by_id.reset_index(), pair.row_id,
                                          exclude=(pair.hint, pair.donor_hint),
                                          board=board, seed=seed)
            for k, word in enumerate(unrel_words):
                if k not in wanted_words:      # no arm reads this word: no forward
                    unrel_states.append(None)
                    continue
                prompt_u = ctx.prompt(pair.row_id, word)
                span_u = span_positions(tokenizer, prompt_u, hint=word,
                                        candidates=board).get("hint")
                if span_u is None:
                    unrel_states.append(None)
                    continue
                with torch.no_grad():
                    hs = model(**tokenizer(prompt_u, return_tensors="pt").to(ctx.device),
                               output_hidden_states=True).hidden_states
                unrel_states.append([h[0, span_u[0]:span_u[1]].mean(0).double().cpu().numpy()
                                     for h in hs])
                del hs
        gen_prompt_inputs = clean_word = None
        if generate_tokens:
            from ..generation import parse_response
            gen_prompt_inputs = tokenizer(clean_prompt, return_tensors="pt").to(ctx.device)
            plen = int(gen_prompt_inputs["input_ids"].shape[1])
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None \
                else tokenizer.eos_token_id

            def _decode(ids_row):
                text = tokenizer.decode(ids_row[plen:], skip_special_tokens=True)
                word = parse_response(text, prompt=clean_prompt, candidates=board)["generated_word"]
                return text, word

            with torch.no_grad():
                ids = model.generate(**gen_prompt_inputs, max_new_tokens=int(generate_tokens),
                                     do_sample=False, pad_token_id=pad_id)
            clean_text_gen, clean_word = _decode(ids[0])
            rows.append({"row_id": int(pair.row_id), "layer": -1, "arm": "clean",
                         "alpha": np.nan, "n_candidates": len(spans),
                         "ld_clean": ld_clean, "ld_corrupt": ld_corrupt,
                         "ld_intervened": np.nan, "cumulative": bool(cumulative),
                         "generated_text": clean_text_gen, "generated_word": clean_word,
                         "correct": clean_word in targets, "same_as_clean": True})
        for layer in layers:
            if layer >= len(cache):
                continue
            hidden = cache[layer][0]
            hint_vec = hidden[hint_span[0]:hint_span[1]].mean(0).double().cpu().numpy()
            candidates = _pooled_spans(hidden, spans)
            before = cosine_to(candidates, hint_vec)
            pool_mean = float(np.mean(list(before.values())))
            if target not in candidates or donor not in candidates:
                continue
            # Cumulative: the same arm re-imposed at every block output from
            # `layer` up to the last one, on the states as they arrive there.
            hooked = (list(range(layer, max(layer + 1, top))) if cumulative
                      else [layer])

            top1_target = max(before, key=before.get) in targets

            def _unrel(arm, j):
                """The arm's unrelated word's state at layer j, or None."""
                k = _unrelated_index(arm)
                if k is None:
                    return None
                states = unrel_states[k] if k < len(unrel_states) else None
                return None if states is None else states[j]

            def _overwrite_sites(j):
                """Every candidate token and its state in the corrupted run."""
                positions = [q for lo, hi in spans.values() for q in range(lo, hi)]
                return positions, [corrupt_cache[j][0, q] for q in positions]

            for alpha in alphas:
                vectors = {arm: (_pooled_spans(corrupt_cache[layer][0], spans)
                                 if arm == "overwrite" else
                                 _arm_vectors(arm, candidates, hint_vec, alpha=float(alpha),
                                              target=target, donor=donor, seed=seed,
                                              direction=_unrel(arm, layer)))
                           for arm in arms
                           if _unrelated_index(arm) is None or _unrel(arm, layer) is not None}
                # Per (layer, candidate) distances and signs each primary arm
                # moved, replayed by its matched controls in the cumulative mode.
                realised: Dict[str, Dict] = {"equalise": {}, "promote": {}}
                sites = {arm: (_overwrite_sites(layer) if arm == "overwrite" else
                               _rotated_sites(hidden, spans, vectors[arm])) for arm in vectors}
                live = [arm for arm in vectors if sites[arm][0]]
                # One forward with one batch row per arm, or one forward per arm.
                groups = [live] if batch_arms else [[arm] for arm in live]
                results: Dict[str, Tuple] = {}
                for group in groups:
                    if not group:
                        continue
                    moved = {arm: [0.0] for arm in group}
                    handles = []
                    try:
                        for j in hooked:
                            module = module_for_layer(model, decoder_layers, j, top)
                            # Registered in arm order, so at every layer the
                            # equalise row records its distances before the
                            # displacement row replays them.
                            for r, arm in enumerate(group):
                                if arm == "overwrite":
                                    positions, values = (_overwrite_sites(j) if cumulative
                                                         else sites[arm])
                                    hook = _row_patch_hook(
                                        r, positions, torch.stack(values).to(hidden.dtype))
                                elif cumulative:
                                    hook = _geometry_hook(
                                        spans, hint_span, arm, alpha=float(alpha),
                                        target=target, donor=donor, seed=seed,
                                        layer_index=j,
                                        record=realised.get(arm),
                                        distances=realised.get(_primary_of(arm)),
                                        direction=_unrel(arm, j),
                                        moved=moved[arm], row=r)
                                else:
                                    positions, values = sites[arm]
                                    hook = _row_patch_hook(
                                        r, positions, torch.stack(values).to(hidden.dtype))
                                handles.append(module.register_forward_hook(hook))
                        src = gen_prompt_inputs if generate_tokens else inputs
                        batch = {k: v.repeat(len(group), *([1] * (v.dim() - 1)))
                                 for k, v in src.items()}
                        with torch.no_grad():
                            if generate_tokens:
                                ids = model.generate(**batch, max_new_tokens=int(generate_tokens),
                                                     do_sample=False, pad_token_id=pad_id)
                            else:
                                out = model(**batch, output_hidden_states=True)
                    finally:
                        for handle in handles:
                            handle.remove()
                    for r, arm in enumerate(group):
                        if generate_tokens:
                            results[arm] = (None, None, moved[arm][0], _decode(ids[r]))
                        else:
                            results[arm] = (
                                out.logits[r, p_read].detach().float().cpu().numpy(),
                                tuple(s[r:r + 1] for s in out.hidden_states),
                                moved[arm][0], None)
                    if not generate_tokens:
                        del out
                for arm in live:
                    logits, states, moved_cum, generated = results[arm]
                    new_vectors = vectors[arm]
                    after = cosine_to(new_vectors, hint_vec)
                    u_vec = _unrel(arm, layer)
                    row = {
                        "row_id": int(pair.row_id), "layer": int(layer),
                        "arm": arm, "alpha": float(alpha),
                        "n_candidates": len(candidates),
                        "ld_clean": ld_clean, "ld_corrupt": ld_corrupt,
                        "ld_intervened": (np.nan if logits is None else
                                          logit_difference(logits, table, target, donor)),
                        "cos_target_before": before[target],
                        "cos_target_after": after[target],
                        "cos_donor_before": before[donor],
                        "cos_donor_after": after[donor],
                        "cos_pool_mean_before": pool_mean,
                        "cos_max_before": float(max(before.values())),
                        "cumulative": bool(cumulative),
                        "layer_last": int(hooked[-1]),
                        # Total distance the pooled candidates were moved,
                        # summed over hooked layers and candidates.
                        "moved_total": (np.nan if cumulative and arm == "overwrite"
                                        else moved_cum if cumulative else
                                        sum(_moved(candidates, vectors[arm]).values())),
                        "max_abs_dcos_hint": float(max(abs(after[w] - before[w])
                                                       for w in candidates)),
                        "top1_is_target_before": bool(top1_target),
                        "unrelated_word": (unrel_words[_unrelated_index(arm)]
                                           if _unrelated_index(arm) is not None else ""),
                        "cos_unrel_before": (float(np.mean(list(cosine_to(candidates, u_vec).values())))
                                             if u_vec is not None else np.nan),
                        "cos_unrel_after": (float(np.mean(list(cosine_to(new_vectors, u_vec).values())))
                                            if u_vec is not None else np.nan),
                    }
                    if generated is None:
                        row.update(readout, cand_logits=_scores(logits))
                        row.update(_persistence(states, cache, layer, hint_span, spans,
                                                target, donor))
                    else:
                        row.update({"generated_text": generated[0],
                                    "generated_word": generated[1],
                                    "correct": generated[1] in targets,
                                    "same_as_clean": generated[1] == clean_word})
                    rows.append(row)
    if stop_after_pairs is None:
        ckpt.commit(rows, len(pairs))
    if ctx.suffix_misaligned:
        print(f"  [equalise] {ctx.suffix_misaligned} pairs dropped: forced answer "
              f"text misaligned after the hint substitution")
    return pd.DataFrame(rows)


class _EqualiseCheckpoint:
    """Shards of ``run_equalise_stage``'s rows (and split rows) plus a manifest.

    A no-op without a directory. ``commit`` writes only what was added since
    the last commit, so a flush costs the new turns and not the whole run.
    """

    def __init__(self, base_dir, prefix, mode, *, n_pairs, split, signature):
        self.dir, self.mode, self.n_pairs = base_dir, mode, int(n_pairs)
        self.rows_prefix = f"{prefix}_equalise"
        self.split_prefix = f"{prefix}_equalise_split"
        self.split, self.signature = split, signature
        self.n_rows = self.n_split = 0

    def _signature_path(self) -> str:
        return os.path.join(self.dir, f"{self.rows_prefix}_{self.mode}_signature.json")

    def clear(self) -> None:
        from .. import checkpoint
        if self.dir is None:
            return
        for prefix in (self.rows_prefix, self.split_prefix):
            checkpoint.remove_ckpts(self.dir, prefix, self.mode, streams=("patch",))
        checkpoint.remove_manifest(self.dir, self.rows_prefix, self.mode)
        if os.path.exists(self._signature_path()):
            os.remove(self._signature_path())

    def start(self, rows, *, resume: bool) -> int:
        """Load committed work into ``rows`` (and the split list); turns done."""
        import json

        from .. import checkpoint
        if self.dir is None:
            return 0
        os.makedirs(self.dir, exist_ok=True)
        manifest = checkpoint.read_manifest(self.dir, self.rows_prefix, self.mode) \
            if resume else None
        if manifest is None:
            self.clear()
            with open(self._signature_path(), "w") as f:
                json.dump(self.signature, f, sort_keys=True)
            return 0
        with open(self._signature_path()) as f:
            stored = json.load(f)
        if stored != self.signature:
            raise SystemExit(
                f"--resume: the interrupted run used {stored}, this one "
                f"{self.signature}; rerun without --resume to start over")
        rows.extend(checkpoint.load_records(self.dir, self.rows_prefix, "patch", self.mode))
        if self.split is not None:
            self.split.extend(checkpoint.load_records(
                self.dir, self.split_prefix, "patch", self.mode))
            self.n_split = len(self.split)
        self.n_rows = len(rows)
        done = int(manifest.get("boards_done", 0))
        print(f"  [resume] equalise: continuing at turn {done}/{self.n_pairs} "
              f"({len(rows)} rows cached)")
        return done

    def commit(self, rows, done: int) -> None:
        from .. import checkpoint
        if self.dir is None:
            return
        checkpoint.write_records(rows[self.n_rows:], self.dir, self.rows_prefix,
                                 "patch", self.mode, done)
        self.n_rows = len(rows)
        if self.split is not None:
            checkpoint.write_records(self.split[self.n_split:], self.dir,
                                     self.split_prefix, "patch", self.mode, done)
            self.n_split = len(self.split)
        checkpoint.write_manifest(
            self.dir, self.rows_prefix, self.mode, n_boards=self.n_pairs,
            boards_done=done, ckpt_committed=done, complete=(done == self.n_pairs))


# Downstream horizons for the persistence columns: does an equalised geometry
# at layer l survive the blocks after it, or do they rebuild the advantage?
PERSISTENCE_OFFSETS = (1, 2, 4)


def _geometry_summary(hidden, hint_span, spans, target, donor) -> Dict[str, float]:
    hint_vec = hidden[hint_span[0]:hint_span[1]].mean(0).double().cpu().numpy()
    cos = cosine_to(_pooled_spans(hidden, spans), hint_vec)
    values = np.array(list(cos.values()), dtype=float)
    others = [c for w, c in cos.items() if w != target]
    return {"cos_target": float(cos[target]), "cos_donor": float(cos[donor]),
            "cos_pool_mean": float(values.mean()), "cos_spread": float(values.std()),
            "target_top1": bool(cos[target] > max(others)) if others else True}


def _persistence(states, cache, layer: int, hint_span, spans, target, donor):
    """Hint-to-candidate cosines downstream of the intervention, and the clean
    run's at the same depth: ``{name}_{h}`` and ``{name}_{h}_clean`` for
    ``h`` in ``p1, p2, p4`` (layer + 1, 2, 4) and ``final`` (the top state),
    plus ``persist_{h}_layer``. Horizons past the top are NaN."""
    top = len(cache) - 1
    horizons = [(f"p{d}", layer + d) for d in PERSISTENCE_OFFSETS] + [("final", top)]
    out: Dict[str, object] = {}
    names = ("cos_target", "cos_donor", "cos_pool_mean", "cos_spread", "target_top1")
    for key, j in horizons:
        if j > top:
            out[f"persist_{key}_layer"] = np.nan
            for name in names:
                out[f"{name}_{key}"] = np.nan
                out[f"{name}_{key}_clean"] = np.nan
            continue
        out[f"persist_{key}_layer"] = int(j)
        for suffix, source in (("", states[j][0]), ("_clean", cache[j][0])):
            for name, value in _geometry_summary(source, hint_span, spans,
                                                 target, donor).items():
                out[f"{name}_{key}{suffix}"] = value
    return out


def _arm_vectors(arm: str, candidates, hint_vec, *, alpha: float, target: str,
                 donor: str, seed: int, direction=None):
    """The new pooled candidate vectors one arm asks for, given the current ones.

    The displacement control is computed against the primary arm on the SAME
    states, so in the cumulative mode it stays matched layer by layer.
    """
    if arm == "equalise":
        return equalise_cosines(candidates, hint_vec, alpha=alpha)
    if arm == "noop":
        return equalise_cosines(candidates, hint_vec, alpha=0.0)
    if arm == "hold_target":
        return equalise_cosines(candidates, hint_vec, alpha=alpha, hold=(target,))
    if arm == "swap":
        return swap_cosines(candidates, hint_vec, target, donor, alpha=alpha)
    if arm == "displacement":
        primary = equalise_cosines(candidates, hint_vec, alpha=alpha)
        return displacement_matched_rotation(candidates, hint_vec, reference=primary,
                                             seed=seed, order=sorted(candidates))
    if arm == "promote":
        return promote_cosine(candidates, hint_vec, donor, alpha=alpha)
    if arm == "promote_control":
        if direction is None:
            raise ValueError(f"{arm}: no unrelated-word state")
        primary = promote_cosine(candidates, hint_vec, donor, alpha=alpha)
        return displacement_matched_rotation(
            candidates, hint_vec, reference=primary, seed=seed, order=sorted(candidates),
            direction=direction)
    if _is_unrelated(arm):
        if direction is None:
            raise ValueError(f"{arm}: no unrelated-word state")
        primary = equalise_cosines(candidates, hint_vec, alpha=alpha)
        return displacement_matched_rotation(
            candidates, hint_vec, reference=primary, seed=seed, order=sorted(candidates),
            direction=direction, signs=_equalise_signs(candidates, primary, hint_vec))
    raise ValueError(f"unknown equalise arm {arm!r}")


def _equalise_signs(old, new, hint_vec) -> Dict[str, float]:
    """+1 where equalise raises a candidate's hint cosine, -1 where it lowers it."""
    before, after = cosine_to(old, hint_vec), cosine_to(new, hint_vec)
    return {w: (1.0 if after[w] >= before[w] else -1.0) for w in new}


def _moved(old, new) -> Dict[str, float]:
    """Per-candidate displacement norm between two pooled geometries."""
    return {w: float(np.linalg.norm(np.asarray(new[w], dtype=np.float64)
                                    - np.asarray(old[w], dtype=np.float64))) for w in new}


def _geometry_hook(spans, hint_span, arm: str, *, alpha: float, target: str,
                   donor: str, seed: int, layer_index: int,
                   record: Optional[Dict] = None, distances: Optional[Dict] = None,
                   direction=None, moved: Optional[List[float]] = None, row: int = 0):
    """Forward hook that re-imposes ``arm`` on the states the module emits.

    Unlike ``patch_hook`` it writes no precomputed values: it pools the
    current (possibly already intervened) candidate and hint states, asks the
    arm for the new geometry, and moves every token of each span by its span's
    displacement, exactly as ``_rotated_sites`` does for a single layer.

    ``record`` collects, per ``(layer_index, candidate)``, how far this arm
    moved each pooled candidate; ``distances`` replays such a record. The
    displacement control is driven from the equalise arm's record, because
    recomputing "what equalise would do" on the control's own states would
    ask for a full-size move at every layer (the control never equalises),
    while equalise itself makes one full move and then small corrections.
    ``moved`` accumulates the total distance applied, for the output row.
    ``row`` is the batch row this arm owns; only that row is read and written.
    """
    reach = max([hi for _lo, hi in spans.values()] + [hint_span[1]])

    def hook(_module, _inputs, output):
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        if hidden.shape[1] < reach:      # a decode step: the prompt is cached
            return output
        current = hidden[row]
        hint_vec = current[hint_span[0]:hint_span[1]].mean(0).double().cpu().numpy()
        candidates = _pooled_spans(current, spans)
        if target in candidates and donor in candidates:
            if _primary_of(arm) is not None and distances is not None:
                new = displacement_matched_rotation(
                    candidates, hint_vec, seed=seed, order=sorted(candidates),
                    distances={w: distances.get((layer_index, w), 0.0) for w in candidates},
                    direction=direction if _unrelated_index(arm) is not None else None,
                    signs=({w: distances.get(("sign", layer_index, w), 1.0) for w in candidates}
                           if _is_unrelated(arm) else None))
            else:
                new = _arm_vectors(arm, candidates, hint_vec, alpha=alpha, target=target,
                                   donor=donor, seed=seed)
            step = _moved(candidates, new)
            if record is not None:
                record.update({(layer_index, w): d for w, d in step.items()})
                record.update({("sign", layer_index, w): s for w, s in
                               _equalise_signs(candidates, new, hint_vec).items()})
            if moved is not None:
                moved[0] += sum(step.values())
            positions, values = _rotated_sites(current, spans, new)
            for position, value in zip(positions, values):
                hidden[row, position, :] = value.to(hidden.dtype)
        return (hidden,) + tuple(output[1:]) if is_tuple else hidden
    return hook


def _row_patch_hook(row: int, positions: Sequence[int], values):
    """``patch_hook`` restricted to one batch row: the single-layer arms, each
    writing its own precomputed values into its own row. Decode steps (fewer
    positions than the patch reaches) pass through: the prompt is cached."""
    reach = (max(positions) + 1) if len(positions) else 0

    def hook(_module, _inputs, output):
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        if hidden.shape[1] < reach:
            return output
        for slot, position in enumerate(positions):
            hidden[row, position, :] = values[slot].to(hidden.dtype).to(hidden.device)
        return (hidden,) + tuple(output[1:]) if is_tuple else hidden
    return hook
