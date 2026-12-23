r"""Schema of the workbench bundle (``app/data/``), schema version 1.

The bundle is written by ``python -m codenames.app.build --output-dir output
--out app/data`` and read through ``codenames.app.store`` (never by path from
the UI). It is plain JSON. Every number is a finite float or int; a value that
could not be computed is ``null`` (JSON has no NaN). Nothing in the bundle is
invented: a quantity whose source run is absent is left out, and the model's
``manifest.models.<m>.available`` / ``missing`` / ``notes`` say so.

Layout::

    manifest.json                 build metadata, availability, sources, validation
    board_index.json              all 7,703 turns, one record each
    aggregates/<model>.json       per-model curves over turns (the paper's figures)
    boards/<model>/<row_id>.json  one turn in full, for the showcase turns only

Conventions used everywhere
---------------------------
model        ``mistral`` | ``qwen`` | ``llama`` (Mistral-7B-Instruct-v0.2,
             Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct).
row_id       the turn's index in the CULTURAL CODES Duet CSV after
             ``codenames.data.load_dataset`` (0..7702). Condition ``no_social``.
candidates   ``sorted(targets + black + tan)``; every per-candidate array in a
             board file follows this order.
layer        hidden-state index ``0..L`` (``L`` = 32, 28, 32): 0 is the
             embedding output, ``l`` the output of block ``l``, ``L`` the
             post-final-norm state. Arrays "by layer" have ``L + 1`` entries
             (``n_states``) unless they carry their own ``layer`` list.
             Attention is per block: ``layer`` 1..L (block ``l`` reads state
             ``l - 1`` and writes state ``l``).
peaks        the two cosine top-1 peaks (Mistral 5/23, Qwen 9/22, Llama 5/22).
cosine       cosine similarity of mean-pooled span vectors to the hint's
             mean-pooled vector at the same layer (unitless, -1..1).
p_star, p_read  p* is the first token of the generated answer word; the
             model is read at ``p_read = p* - 1`` (the position whose
             next-token prediction is the answer). Absolute token index into
             the prompt + generation sequence.
LD           logit difference ``logit(clean target) - logit(donor target)`` at
             p_read, in logits, first sub-word of the surface variant used by
             the causal pipeline.
effect e     unitless fraction. Patching: ``(LD_patched - LD_corrupt) /
             (LD_clean - LD_corrupt)`` for denoise (sufficiency), ``1 - that``
             for noise (necessity); 1 = the site carries the full difference.
             Rotation: ratio of sums ``sum(LD_clean - LD_int) / sum(LD_clean -
             LD_corrupt)`` over turns (``analysis.equalise_summary``).
CI           95% turn-level percentile bootstrap (10,000 draws, seed 2026,
             unless ``n_boot`` in the file says otherwise; the cumulative run
             uses 2,000, as in the ledger).

manifest.json
-------------
::

    {"schema": 1, "built": "2026-12-23T11:02:10-0300", "build_seconds": 2710.4,
     "condition": "no_social", "seed": 2026,
     "args": {"output_dir": "output", "n_boot": 10000, "n_boot_small": 2000,
              "top_k": 5, "max_boards": null},
     "models": {
       "mistral": {
         "label": "Mistral-7B-Instruct-v0.2", "hf_id": "mistralai/Mistral-7B-Instruct-v0.2",
         "n_layers": 32, "n_states": 33, "peaks": [5, 23], "chat_template": "mistral_inst",
         "available": {"geometry": true, "projection": true, "lens_aggregate": true,
                       "lens_per_turn": true, "lens_tuned_per_turn": true,
                       "lens_top_tokens": true, "patching_denoise": true,
                       "patching_noise": true, "rotation": ["cum", "dose", "persist", "sweep"],
                       "attention": true, "generation": true},
         "n_board_files": 1590, "showcase_row_ids": [14, 16, ...],
         "notes": ["mistral: cumulative displacement control INVALID (...)"],
         "missing": ["rotation gate: mistral_causal_equalise_gate_no_social.parquet"],
         "sources": {"generations": {"path": "output/mistral_outputs/mistral_generation_no_social.csv",
                                     "bytes": 1081477, "mtime": "2026-12-22T20:14:12"}, ...},
         "build_seconds": 1012.3}, ...},
     "files": {"board_index": "board_index.json",
               "aggregates": {"mistral": "aggregates/mistral.json", ...},
               "boards": {"mistral": "boards/mistral/{row_id}.json", ...}},
     "sizes_bytes": {"boards/mistral": 98123456, "aggregates/mistral.json": 412345, ...},
     "validation": {"n_checks": 176, "n_pass": 170, "n_fail": 0, "n_skipped": 6,
                    "checks": [{"model": "mistral", "check": "geometry cosine top-1 L5",
                                "expected": 0.525, "tol": 0.0005, "found": 0.5246,
                                "status": "pass"}, ...]}}

``available`` says which panels can be drawn for the model; ``rotation`` lists
the rotation runs present (``sweep``: single-layer sweep at every layer;
``dose``: alpha 0.25..1 at the peaks; ``cum``: cumulative from a start layer to
the last block; ``persist``: single-layer runs with persistence read-outs;
``gate``: the method gate on the 150-turn pilot draw, present for Llama
only; its alpha 0 cells are the identity check, not an effect). ``missing``
names expected source files that were absent; ``notes`` explains every
omission or caveat found at build time. ``validation.checks`` lists every
ledger check (``codenames.app.validate``): ``status`` is ``pass``, ``FAIL`` or
``skipped`` (inputs absent, with ``why``); ``tol`` is the allowed absolute
difference (half a unit of the ledger's printed precision).

board_index.json
----------------
::

    {"schema": 1, "condition": "no_social", "n_turns": 7703,
     "models": ["mistral", "qwen", "llama"],
     "turns": [{"row_id": 114, "hint": "folklore", "targets": ["leprechaun"],
                "black": ["trip", "angel", "racket"],
                "candidates": ["angel", "center", ..., "trip"],
                "models": {"mistral": {"answer": "leprechaun", "correct": true,
                                       "rank_at": {"5": 1, "23": 1, "32": 4},
                                       "has": {"board_file": true, "vectors": true,
                                               "lens": true, "patching": true,
                                               "rotation": ["cum", "dose", "persist", "sweep"],
                                               "attention": true}},
                           "qwen": {...}, "llama": {...}}}, ...]}

answer       the generated word (``null`` if none was parsed); ``correct``:
             it is one of the targets.
rank_at      cosine rank (1 = closest to the hint) of the best-ranked target
             among the candidates, at each peak and the last layer.
has          which per-turn data exist for this turn: ``board_file`` (a file
             under ``boards/<model>/``), ``vectors`` (in the 100-board vector
             subsample, so a 2-D projection exists), ``lens`` (p* resolved, so
             the lens was read), ``patching`` (in the causal grid),
             ``rotation`` (runs that include the turn), ``attention``.

aggregates/<model>.json
-----------------------
::

    {"schema": 1, "model": "mistral", "layers": [0, ..., 32],
     "geometry": {"layer": [...], "top1": [...], "top1_lo": [...], "top1_hi": [...],
                  "margin": [...], "margin_lo": [...], "margin_hi": [...], "n": [7703, ...],
                  "csv_mean_margin": [...], "csv_adjusted_margin": [...],
                  "csv_mean_anisotropy": [...], "concordance": [...]},
     "geometry_peaks": [5, 23],
     "generation": {"n_turns": 7703, "accuracy": 0.6172, "in_candidates": 0.8765,
                    "word_first": 0.1296, "n_p_star_resolved": 6752,
                    "accuracy_p_star_resolved": 0.7041, "note": "..."},
     "pairs": {"source": "...", "draws": {"confirmatory": {"sample_size": 1500,
               "pilot_excluded": 150, "n_pairs": 1468, "n_causal_turns": 1468}}},
     "lens": {"answer": {"raw": {"layer": [...], "top1": [...], "ci_lo": [...],
                                 "ci_hi": [...], "mrr": [...], "n": [...]},
                         "tuned": {...}},
              "shuffle": {"raw": {...}, "tuned": {...}},
              "trained_vs_random": {"raw": {...}},
              "random_init": {...},                      # Qwen only
              "calibration": {"agreement": ..., "passes_gate": true, ...},
              "matched_position": {"hint": {...}, "cand_target": {...}}},
     "patching": {"layers": [...], "n_boot": 10000,
                  "denoise": {"n_turns": 1454,
                              "roles": {"hint": {"run": "base", "mean": [...], "lo": [...],
                                                 "hi": [...], "n": [...],
                                                 "null_matched": [...], "minus_null": [...],
                                                 "beats_null": [...], "survives_fdr": [...],
                                                 "exceeds_perm": [...]}, ...},
                              "null_pooled": {"base": [...]},
                              "perm_threshold": {"base": 0.134}},
                  "noise": {...}},
     "rotation": {"arms": ["equalise", "hold_target", "swap", "displacement"],
                  "effect_unit": "fraction", "n_boot": 10000,
                  "sweep": {"n_turns": 1468, "n_boot": 10000, "layers": [...],
                            "alphas": [1.0],
                            "cells": {"1": {"equalise": {"layer": [...], "e": [...],
                                                         "lo": [...], "hi": [...], "n": [...],
                                                         "flip_rate": [...],
                                                         "flip_rate_clean_correct": [...],
                                                         "mean_abs_dld": [...]}, ...}},
                            "ld_clean_mean": 10.26, "ld_corrupt_mean": -6.58,
                            "denominator_mean": 16.84, "share_ld_clean_negative": 0.131},
                  "dose": {... "cells": {"0.25": {...}, "0.5": {...}, "0.75": {...}, "1": {...}}},
                  "cum": {... "displacement_control_valid": false,
                          "displacement_control_note": "...", "layer_last": 31,
                          "persistence": [...]},
                  "persist": {"n_turns": 1468, "start_layers": [5, 7, 23],
                              "persistence": [{"layer": 5, "arm": "equalise", "alpha": 1.0,
                                               "n": 1468, "horizon": ["p1", "p2", "p4", "final"],
                                               "horizon_layer": [6, 7, 9, 32],
                                               "spread": [...], "spread_clean": [...],
                                               "target_top1": [...], "target_top1_clean": [...],
                                               "target_advantage": [...],
                                               "target_advantage_clean": [...]}, ...]},
                  "gate": {...},                             # Llama: same shape as sweep
                  "key_numbers": [{"key": "equalise L5 a=1", "value": 0.0168, "lo": 0.0141,
                                   "hi": 0.0194, "source": "sweep"}, ...]},
     "attention": {"layer": [1, ..., 32], "to_hint": [...], "to_cand_target": [...],
                   "to_cand_other": [...], "to_scaffold": [...], "to_generation": [...],
                   "n_turns": 6752, "note": "..."}}

geometry.top1      share of turns whose cosine rank-1 candidate is a target
                   (as ``analysis_concordance_by_layer.csv``); ``_lo``/``_hi``
                   bootstrap CI (5,000 draws).
geometry.margin    mean over turns of (mean cosine to targets - mean cosine to
                   non-targets), raw cosine units; ``csv_*`` are the same
                   layer's columns of ``*_layer_margins_mean_no_social.csv``
                   (``csv_adjusted_margin``, ``csv_mean_anisotropy`` copied
                   as is); ``concordance`` is the ``concordance`` column of
                   ``analysis_concordance_by_layer.csv``, copied as is.
generation         ``accuracy``: generated word is a target, all turns;
                   ``accuracy_p_star_resolved``: the same on turns whose answer
                   word was located in the generation (the lens population);
                   ``word_first``: share of generations that start with the
                   answer (no scaffold before it).
lens.answer        logit lens at p_read: ``top1`` = share of resolved turns
                   whose highest-scoring candidate is a target; candidate score
                   = max over the word's surface variants of the first
                   sub-word's logit; ``raw`` applies the final RMSNorm and the
                   unembedding (no norm at the last state), ``tuned`` first
                   applies the per-layer affine translator (identity at the last
                   state). ``mrr`` mean reciprocal rank of the best target.
lens.shuffle       label-shuffle null (``lens.analysis.shuffle_control``):
                   top-1 with target/non-target labels permuted, and its 97.5th
                   percentile; ``trained_vs_random``: the curve against the
                   random-init Qwen curve (``delta``, ``exceeds_random_ci``);
                   ``random_init``: the random-init Qwen curve itself;
                   ``calibration``: final-layer agreement of the lens with the
                   generation and whether it passes the paper's gate;
                   ``matched_position``: the lens read at the hint and
                   target-word positions instead of p_read. All copied from
                   ``output/lens_analysis/*.csv``.
patching.<dir>.roles.<role>
                   per-layer mean effect of patching that role's tokens (width
                   1) for ``denoise`` (sufficiency) or ``noise`` (necessity).
                   ``run``: ``base`` (the confirmatory grid) or ``untested``
                   (the follow-up run on the remaining roles, noise only, Mistral
                   only). ``n``: turns with a finite effect in the cell (0 =
                   cell absent). ``null_matched``: mean effect of the
                   count-matched random-site null for those turns;
                   ``minus_null``: paired mean difference; ``beats_null``,
                   ``survives_fdr`` (BH q = 0.05 over the run's cells),
                   ``exceeds_perm`` (the sign-flip family-wise threshold
                   ``perm_threshold``) are the paper's three gates.
                   ``null_pooled``: the mean over the run's role cells of
                   ``null_matched`` (the ledger's "pooled per layer" null).
                   Roles: ``prefix, hint, post_hint, list_scaffold,
                   cand_target, cand_donor, cand_other, question, final,
                   generation`` (``causal.basis.ROLES``) and the derived
                   ``p_read, scaffold`` (generated tokens before p_read),
                   ``list_end, question_tail, cand_all``
                   (``causal.grid.grid_role_positions``).
rotation.<kind>.cells.<alpha>.<arm>
                   ``e`` is the ratio-of-sums effect at each listed ``layer``
                   with its bootstrap ``lo``/``hi``; ``flip_rate``: share of
                   turns with LD_int < 0 (donor preferred after the
                   intervention); ``flip_rate_clean_correct``: the same among
                   turns with LD_clean > 0;
                   ``mean_abs_dld``: mean |LD_int - LD_clean| (logits). Arms:
                   ``equalise`` (pull every candidate to the pool-mean cosine
                   with the hint), ``hold_target`` (equalise all but the
                   target), ``swap`` (exchange target and donor cosines),
                   ``displacement`` (the distance-matched random-direction
                   control).
rotation.*.persistence  means over turns, per (start layer, arm), at the
                   horizons ``p1, p2, p4`` (1, 2, 4 blocks downstream; the
                   actual layers in ``horizon_layer``) and ``final``:
                   ``spread`` (population SD of candidate cosines to the hint),
                   ``target_top1`` (share with the target closest to the hint),
                   ``target_advantage`` (target cosine minus pool mean); each
                   with its ``_clean`` (no intervention) counterpart.
key_numbers        the ledger's headline rotation numbers recomputed by
                   ``analysis.equalise_summary.key_numbers`` (for Mistral also
                   the random-init Qwen null).
attention          mean (over heads and turns) attention mass from p_read to
                   each region, per block.

boards/<model>/<row_id>.json
----------------------------
::

    {"schema": 1, "model": "mistral", "row_id": 114, "hint": "folklore",
     "candidates": ["angel", ..., "trip"], "word_type": ["black", "tan", ...],
     "targets": ["leprechaun"], "layers": [0, ..., 32],
     "answer": {"generated_text": "The word that best matches ... \"leprechaun\". ...",
                "generated_word": "leprechaun", "correct": true, "in_candidates": true},
     "pair": {"donor_row_id": 544, "clean_target": "leprechaun", "donor_target": "ghost",
              "hint": "folklore", "donor_hint": "spooky", "draw": "confirmatory"},
     "geometry": {"cos": [[0.0726, 0.3138, ...], ...],       # [candidate][layer]
                  "rank": [[2, 6, ...], ...],                # [candidate][layer], 1 = closest
                  "target_best_rank": [1, 1, ...],           # [layer]
                  "top1_word": ["leprechaun", ...]},         # [layer]
     "projection": {"method": "hint_polar_procrustes", "unit": "degrees",
                    "xy": [[[-44.285, 73.528], ...], ...],   # [layer][candidate][x, y]
                    "explained_2d": [0.1868, ...],           # [layer]
                    "radius_source": "metrics",
                    "max_abs_cos_dev_vectors_vs_metrics": 0.0},
     "tokens": {"text": ["<s>", "<s>", "[", "INST", "]", " You", ...],
                "role": ["prefix", ...], "n_prompt": 123, "p_star": 137, "p_read": 136,
                "p_read_resolved": true,
                "derived": {"p_read": [136], "scaffold": [123, ..., 135], "list_end": [106],
                            "question_tail": [119, 120, 121], "cand_all": [33, 37, ...]},
                "spans": {"hint": [20, 23], "angel": [33, 34], ...}},
     "lens": {"p_star": 137, "p_read": 136,
              "raw": {"score": [[...], ...],                 # [candidate][layer], logits
                      "rank": [[...], ...],                  # [candidate][layer]
                      "target_best_rank": [15, 13, ...],     # [layer]
                      "top_tokens": [[["ikk", 3.09], ...], ...]},  # [layer][k] (token, logit)
              "tuned": {...}},
     "patching": {"denoise": {"hint": [0.6002, 0.5938, ...], ...},   # role -> [layer]
                  "noise": {...},
                  "null_denoise": {"base:3": {"matched_roles": "hint", "n_positions": 3,
                                              "effect": [...]}, ...},
                  "null_noise": {...},
                  "n_positions": {"hint": 3, "cand_target": 4, "scaffold": 13, ...}},
     "rotation": {"ld_clean": -4.1797, "ld_corrupt": -18.4814,
                  "sweep": {"equalise": {"layer": [0, ..., 32], "alpha": [1.0, ...],
                                         "ld_intervened": [...], "share": [...],
                                         "cos_target_before": [...], "cos_target_after": [...],
                                         "cos_donor_before": [...], "cos_donor_after": [...],
                                         "cos_pool_mean_before": [...],
                                         "cos_pool_mean_after": [...]}, ...},
                  "dose": {"equalise": {"layer": [5, 5, 5, 5, 23, ...],
                                        "alpha": [0.25, 0.5, 0.75, 1.0, 0.25, ...], ...}, ...},
                  "cum": {"equalise": {..., "layer_last": [31, ...],
                                       "cos_spread_p1": [...], "cos_spread_p1_clean": [...],
                                       "target_top1_p1": [true, ...], ...}, ...},
                  "persist": {...}},
     "attention": {"layer": [1, ..., 32], "to_hint": [...], "to_cand_target": [...],
                   "to_cand_other": [...], "to_scaffold": [...], "to_generation": [...]}}

Sections are present only when the turn has that data (see the board index
``has`` flags); a key that is absent means "not measured for this turn", never
zero.

answer           the model's own generation (greedy) for this turn.
pair             the causal contrast pair: ``clean_target`` (= ``targets[0]``)
                 against ``donor_target``, the donor turn's target, rebuilt
                 with the causal pipeline's own pairing (see caveats).
                 ``draw``: ``confirmatory`` (1,500-turn draw minus the 150
                 pilot turns) or ``pilot`` (the 150-turn gate draw).
geometry         as in the aggregate, for this turn: cosine of each candidate
                 to the hint at each layer, its rank, the best target rank and
                 the rank-1 word.
projection       a 2-D picture of the candidates around the hint at each
                 layer: hint at the origin; each candidate's distance from the
                 origin is its angle to the hint, ``arccos(cos)`` in degrees,
                 taken exactly from ``geometry.cos`` (so the radius is exact,
                 not an approximation); its direction is its position in the
                 top-2 principal plane of the candidates' unit components
                 orthogonal to the hint. Each layer's plane is rotated or
                 reflected onto the previous layer's (orthogonal Procrustes)
                 so the picture does not spin between layers.
                 ``explained_2d``: share of the orthogonal components' energy
                 in that plane (low = the angular arrangement between
                 candidates is only roughly shown; distances to the hint stay
                 exact). Only for turns in the 100-board vector subsample.
                 ``max_abs_cos_dev_vectors_vs_metrics``: agreement between the
                 subsample vectors and the metrics file (a sanity check).
tokens           the prompt + generation, tokenised exactly as the causal
                 runs did (the model's chat template; Mistral's prompt text
                 carries its own ``<s>``, so two BOS tokens appear, as in the
                 runs), with each token's role (``causal.basis``) and the
                 derived role positions. ``n_prompt``: number of prompt tokens
                 (generation starts there). ``p_star``/``p_read`` are absolute
                 indices; ``p_read_resolved`` false means the answer was not
                 found in the generation, so ``p_star`` is null and
                 ``p_read`` falls back to the last token, as the runs did.
                 ``spans``: ``[start, end)`` token ranges of the hint and each
                 candidate.
lens             per-turn lens at p_read: each candidate's score (logits) and
                 rank by layer, raw and tuned, and the top-k vocabulary tokens
                 (decoded) with their logits. Only for turns with p* resolved.
patching         per-turn effect ``e`` by role and layer (width 1), both
                 directions, and the count-matched random-site null draws for
                 this turn (keyed ``run:n_positions``).
rotation         ``ld_clean``/``ld_corrupt`` of this turn in the rotation runs;
                 per run kind and arm, columnar arrays over (layer, alpha):
                 ``ld_intervened`` (logits), ``share`` (this turn's own
                 ``(LD_clean - LD_int) / (LD_clean - LD_corrupt)``, null when
                 the denominator is below 1e-6), and the cosines to the hint of
                 the target, the donor and the pool mean before and after the
                 intervention; ``moved_total`` (total displacement norm,
                 when recorded), ``layer_last`` (cumulative runs), and the
                 persistence read-outs ``{cos_target, cos_donor,
                 cos_pool_mean, cos_spread, target_top1}_{p1,p2,p4,final}``
                 with ``_clean`` counterparts.
attention        this turn's attention mass from p_read, per block.

Caveats the UI must surface
---------------------------
* Per-turn vs aggregate. Aggregate rotation effects are ratios of sums over
  turns; a turn's ``share`` is its own ratio and is noisy (denominators near
  zero give huge values). The mean of per-turn shares is NOT the aggregate
  effect. Patching aggregates are means of per-turn effects, so there the
  per-turn values do average to the aggregate (over finite turns).
* Negative effects are real values, not errors: a patch or rotation can move
  LD away from the clean value (e < 0) or past it (e > 1). Show them.
* ``null`` means not computable: a degenerate denominator (|LD_clean -
  LD_corrupt| < 1e-6), an empty role at that turn (e.g. no scaffold on a
  word-first generation), or a layer the run did not cover.
* Patching LDs are not stored by the grid runs (only ``effect``). The
  ``rotation.ld_clean``/``ld_corrupt`` of a board come from the rotation run,
  whose corrupt run keeps the clean suffix; the grid's corrupt run used the
  hint-substituted suffix. They are the same pair but not the same corrupt
  forward pass, so they must not be combined with the patching effects.
* The cumulative Mistral run's displacement arm is NOT a valid control
  (``rotation.cum.displacement_control_valid`` false): it predates the
  distance-matched control and moved the vectors a full step at every hooked
  layer. Qwen's is valid (equal ``moved_total``). Grey out or label Mistral's.
* The saved ``*_causal_pairs_no_social.csv`` is stale: its donors do not
  match the runs (1.7% / 2.5% agreement). The bundle rebuilds the pairs with
  the runs' own recipe and checks them against the rotation files' stored
  donor cosines (``validate``); use ``pair`` from the bundle.
* Qwen generations almost never have a scaffold before the answer
  (word-first), so its ``scaffold`` role is mostly empty and p_read is the
  last prompt token (the ``final`` role). Its patching ``p_read`` and
  ``final`` curves therefore nearly coincide.
* What exists per model: Mistral has everything (plus the untested-role
  necessity run). Qwen has both patching directions and every rotation run.
  Llama has no patching grid and no attention; its rotation data are the
  142-turn pilot gate (layers 0/5/12/22, alpha 0/1) until a sweep file lands,
  which a rebuild picks up. See ``manifest.models.<m>.available``.
* Lens per-turn data cover only turns with a resolved p* (6,752 / 7,051 /
  7,407); geometry covers all 7,703.
"""

SCHEMA_VERSION = 1

MANIFEST = "manifest.json"
BOARD_INDEX = "board_index.json"
AGGREGATES_DIR = "aggregates"
BOARDS_DIR = "boards"
