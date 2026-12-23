# codenames-interpretability

Layer-wise word representation geometry in transformer language models,
measured on the clue-selection turns of the Codenames Duet word-association
game. This repository holds the experimental code for the thesis, which
compared seven transformer architectures:

> **João Pedro Ferreira Pereira Königs.** *Cross-Architectural Analysis of
> Layer-wise Representations in Transformer Language Models on a Word
> Association Task.* Undergraduate thesis (TCC), Instituto de Informática,
> UFRGS, 2026. Advisor: Prof. Dr. Bruno Iochins Grisci.

The thesis is the reference for the motivation, the full methodology, and the
empirical findings of the geometric study; this repository is the record of how
the measurements were produced. Since the thesis, the repository has grown a
second study, described under [After the thesis](#after-the-thesis), which
asks whether the layers where the geometry peaks are the layers where the model
has its answer, and whether the model uses that similarity at all.

## What this work asks

Where in a transformer's layer stack do the representations of a hint word and
the words it is meant to evoke come closest, and does the answer depend on how
the model attends to context and on how it was trained? The question is posed
through Codenames Duet turns, each of which pairs a human-produced hint with a
small, closed pool of candidate words labelled as targets the hint should
evoke, avoid words it should suppress, and neutrals. At every layer, the
separation between the mean hint-to-target and mean hint-to-non-target cosine
similarities is measured and adjusted for anisotropy so it is comparable
across layers and architectures.

The headline result of the thesis is that the peak separation is not uniformly
at the final layer: its location tracks each model's family. T5's encoder
concentrates it at the output, BERT spreads it across the stack, the causal
decoders peak in early-to-middle layers, and the local-windowed encoder is
strongest at its embedding layer. Random-weight controls show that any
hint–target separation requires training, while the causal decoders' bias
toward earlier-listed candidates is already present at initialisation.

## The model suite

The seven models populate a grid over two architectural properties, attention
pattern and positional encoding, with randomly initialised controls in both
the bidirectional and the causal families. Pretraining objective is recorded
as metadata but is not isolated by the design.

| # | Model | Notebook | Prefix | Attention | PE | Notes |
|---|-------|----------|--------|-----------|------|-------|
| 1 | Mistral-7B-Instruct-v0.2 | `notebooks/01_mistral.ipynb` | `mistral` | Causal | RoPE | Generation enabled |
| 2 | Qwen2.5-7B-Instruct | `notebooks/02_qwen.ipynb` | `qwen` | Causal | RoPE | Generation enabled |
| 3 | Qwen2.5-7B Random Baseline | `notebooks/03_qwen_random.ipynb` | `random_qwen` | Causal | RoPE | Random init, no generation |
| 4 | BERT-base-uncased | `notebooks/04_bert.ipynb` | `bert` | Bidirectional | APE | |
| 5 | BERT-base Random Baseline | `notebooks/05_bert_random.ipynb` | `random_bert` | Bidirectional | APE | Random init |
| 6 | T5-base (encoder only) | `notebooks/06_t5.ipynb` | `t5` | Bidirectional | RPE | |
| 7 | ModernBERT-base | `notebooks/07_modernbert.ipynb` | `modernbert` | Local + global | RoPE | |

Three decoders were added after the thesis and run through the job queue
(see [Remote execution](#remote-execution)) rather than a dedicated notebook:

| Model | Prefix | Role |
|-------|--------|------|
| Llama-3.1-8B-Instruct | `llama` | Third instruction-tuned decoder (geometry, lens, rotation) |
| Mistral-7B-v0.2 (base) | `mistral_base` | Base checkpoint of model 1 (geometry only) |
| Qwen2.5-7B (base) | `qwen_base` | Base checkpoint of model 2 (geometry only) |

## Repository layout

```
codenames-interpretability/
├── codenames/                      # The Python package — the methodology
│   ├── contract.py                 # Frozen experimental parameters
│   ├── data.py                     # Dataset loading and turn sampling
│   ├── prompts.py                  # Prompt construction (three chat-template strategies)
│   ├── spans.py                    # Token-span detection and pooling
│   ├── extraction.py               # Per-board forward pass and metrics
│   ├── loop.py                     # Main extraction loop, both conditions
│   ├── generation.py               # Free-form generation, causal models only
│   ├── sanity.py                   # SC1–SC7 diagnostic functions
│   ├── checkpoint.py, canon_cache.py   # Resume and cross-size reuse
│   ├── comparison.py, diagnostics.py, depcheck.py
│   ├── persistence.py              # File I/O for CSV / parquet / NPZ
│   ├── models/                     # One file per model: load_<name>()
│   ├── lens/                       # Vocabulary-space lens pipeline (raw + tuned)
│   ├── causal/                     # Activation patching and the similarity rotation
│   ├── data_swow.py                # Loader for a second word-association corpus (not yet run)
│   ├── remote/                     # Drive-mediated job queue for Colab runs
│   ├── analysis/                   # Cross-model tables, paper figures, rotation summary
│   └── viz/                        # Per-board heatmaps and 2D projections
├── notebooks/                      # Thin orchestration shells (00 runner, 01–07 per model, 08 lens, 09 causal)
├── tests/
├── pyproject.toml
├── LICENSE
└── README.md
```

The package contains the methodology; each notebook is a short shell that
imports it, loads one model, runs the extraction loop with per-cell visibility,
and writes results. The seven model notebooks (01–07) consume the same
package; `00_runner` drives the job queue, and `08_lens` and `09_causal` run
the GPU stages of the lens and causal studies.

`--model` takes the registry key (`qwen_random`, `bert_random`), while outputs
are written under the prefix in the table (`random_qwen_outputs/`). The
random-init controls also take `--init-seed` for the weight initialisation;
runs at seeds other than the default write to `<prefix>_s<seed>_outputs/`
(seeds 2027 and 2028 were run for both controls), while the contract seed
2026 still fixes sampling, shuffles and bootstrap.

## Methodology in brief

The full methodology, with motivations and definitions, is in Chapters 4 and 5
of the thesis. In operational terms:

For each clue-giving turn drawn from the CULTURAL CODES dataset
\[Shaikh et al., 2023\], a prompt is built containing a task instruction, the
hint, and the candidate list, and a forward pass of the model is intercepted
to retain the hidden state at every layer. The thesis runs over all 7,703
turns the dataset supplies; the CLI defaults to a 2,000-board sample and takes
`--full` for the complete set, while the notebooks run the full dataset. Each
word's span is pooled into a single vector by two procedures reported in
parallel (mean and maximum-norm).

The cosine similarity between the hint vector and each candidate vector is
computed at every layer, and a per-layer separation margin is derived as the
difference between the mean hint-to-target and mean hint-to-non-target cosine.
The margin is reported alongside an anisotropy-adjusted form that divides by
the layer-local standard deviation of pairwise cosines.

Because candidates are presented alphabetically, a candidate's position is
correlated with its identity. To separate the two, each turn is also run under
two random candidate orderings, and the cosine variance is decomposed into a
positional component and an identity component (the per-layer semantic signal
ratio). A per-layer Spearman correlation between candidate position and
cosine-to-hint gives the direction of the confound.

Three further metric families complement the geometry: cosine-rank metrics
(top-1 accuracy, Hit@*k*, mean reciprocal rank) treat the final-layer cosine
ordering as a prediction of the target labels; a generation–geometry
concordance procedure compares that prediction against the free-form
continuation of the two instruction-tuned causal models; and projection
trustworthiness scores the 2D UMAP layouts used in the figures.

Two conditions differ only in the presence of a demographic preamble
describing the clue-giver (`no_social` vs `with_social`); the prompt is
otherwise byte-identical between conditions for a given turn.

## Running the experiments

The extraction is built for Google Colab with a GPU; the 7B causal models need
at least 16 GB of GPU memory, while the encoders run on the free tier. The
post-hoc aggregation and figures run locally.

### Quick start (Colab)

1. Open one of the model notebooks under `notebooks/` in Colab.
2. Run the first cells, which clone and install the package and mount Drive.
3. Set `DATASET_PATH` to your copy of the CULTURAL CODES `clue_generation.csv`.
4. Run the remaining cells in order; each sanity check is its own cell.

### Required data

The experiment depends on the CULTURAL CODES dataset
\[Shaikh et al., 2023\], not redistributed here. It is available at
<https://github.com/SALT-NLP/codenames> under CC BY-SA 4.0.

### Command-line interface

Installing the package exposes `codenames-experiment`:

| Subcommand | Purpose |
|---|---|
| `run` | Run the full experiment for one model |
| `compare` | Run the reference path against an accelerated path and report deltas |
| `validate` | Compare a small run against an existing run directory |
| `preflight` | Pre-flight diagnostic for the random-init models |
| `sanity` | Re-run the SC checks on already-extracted results |
| `doctor` | Verify installed dependencies match the pinned set |
| `visualize` | Render per-board heatmaps and 2D projections (`[viz]` extra) |
| `aggregate` | Build the cross-model tables and figure set (`[viz]` extra) |
| `lens-extract` | Dump per-layer hidden states at the last prompt token, the answer position and the candidate spans (GPU) |
| `lens-tune` | Train tuned-lens translators on generic text (GPU, `[lens]` extra) |
| `lens-apply` | Score board candidates through the raw/tuned lens (offline) |
| `lens-analyze` | Lens trajectory analysis + overlay figures |
| `causal-extract` | Paired clean/corrupted forward passes over the seeded sample (GPU) |
| `causal-scan` | Attribution-patching screen over layers and positions (GPU) |
| `causal-pilot` | Method-validation gate on a pilot draw, run before the full patching (GPU) |
| `causal-patch` | Real activation patches; `--grid` patches every role at every layer (GPU) |
| `causal-steer` | Interventions on the candidate states, including the similarity rotation (GPU) |
| `causal-analyze` | Multiple-comparison correction, bootstrap intervals and figures (offline) |
| `job-submit`, `job-status`, `job-logs`, `job-cancel`, `job-sync`, `job-runner` | Remote execution on Colab (see below) |

A run checkpoints incrementally so a dead Colab runtime can be continued:

```bash
codenames-experiment run \
    --model mistral \
    --dataset /content/drive/MyDrive/Codenames-Research/clue_generation.csv \
    --output-dir /content/drive/MyDrive/Codenames-Research/mistral_outputs \
    --full --resume
```

With `--resume`, the run skips boards already committed to the checkpoint
directory and continues from the last shard; the result is identical to an
uninterrupted run, because board sampling, shuffle seeds, and the vector
subsample are all re-derived deterministically from the contract. Without it,
stale checkpoints are wiped before a fresh run.

`--reuse-canonical` lets a later, larger run reuse the canonical
(`permutation_id=0`) records an earlier, smaller run computed for the boards
they share, skipping those forward passes without changing the output.

Three opt-in acceleration flags trade exact numerical agreement with the
reference path for speed; each is quantified against the reference path by
`compare` before use:

| Flag | What it does |
|---|---|
| `--vectorize-anisotropy` | Replace the O(n²) candidate-pair loop with a single matrix product |
| `--flash-attn` | Load Mistral or Qwen with FlashAttention 2 (requires `flash_attn`) |
| `--batch-size N` | Run N boards through one padded forward pass (default 1 = reference) |

### Lens study (post-thesis extension)

The lens pipeline reads the model's own next-token channel per layer,
restricted to the board candidates, to decide whether the thesis's
cosine–generation gap is metric blindness or representational decay. It is
read both at the last prompt token and at the position that emits the answer
word, and is scoped to the causal decoders (`mistral`, `qwen`, `llama`, and
the random-init `qwen_random`).

Two lens readouts are reported side by side as a deliberate bracket, not as
competing instruments. The **raw logit lens** projects each layer's hidden
state directly through the model's final LayerNorm and unembedding; it assumes
every layer already writes in the final-layer basis, which fails at interior
layers (especially under rotary position encodings) and so biases the measured
emergence depth *late*. The **tuned lens** \[Belrose et al., 2023;
reimplemented in `codenames/lens/tuned.py`\] first passes the hidden state
through a per-layer affine translator, identity-initialised and trained on
generic text to minimise the KL divergence between each layer's projected
logits and the model's own final-layer logits. The translators never see the
board data or the human labels — they learn to read the model's *own*
prediction, not the task — but precisely because they are trained to match
the final answer, they pull interior readouts toward it, biasing emergence
*early* and potentially flattening a genuine dip. Neither lens is treated as
ground truth: the raw–tuned pair brackets the true emergence depth, and
trajectory claims rest on the shapes both readouts agree on. Translator
training (`lens-tune`) is a GPU stage and needs the `[lens]` extra for its
training corpus.

The GPU stages run from `notebooks/08_lens.ipynb` on Colab (extraction
≈ 1.5–3 h per model-condition on an A100, tuned-lens training ≈ 1–2 h per
model); `lens-apply` and `lens-analyze` then run locally on the downloaded
dump:

```
 COLAB A100 (notebooks/08_lens.ipynb)                LOCAL (CLI)
 ┌──────────────────────────────────┐             ┌───────────────────────────────┐
 │ lens-extract: 1 forward/board    │   Drive     │ lens-apply: raw + tuned       │
 │  ─► hidden dump [N, layers+1, d] │  ────────►  │  scoring ─► scores parquet    │
 │  ─► readout weights (LN + head)  │  download   │ lens-analyze: curves, rules,  │
 │ lens-tune: per-layer translators │             │  controls, gate, figures      │
 └──────────────────────────────────┘             └───────────────────────────────┘
```

```bash
codenames-experiment lens-apply   --model mistral --dataset data/clue_generation.csv \
    --output-dir output/mistral_outputs --full --conditions no_social
codenames-experiment lens-analyze --output-root output \
    --models mistral,qwen --random-model random_qwen --condition no_social
```

`lens-analyze` writes curves, the decision table, controls,
and per-model overlay figures under `output/lens_analysis/` and
`visualization/lens/`. Interpret nothing before the calibration gate and the
random-init null pass (see the notebook's closing notes).

### Aggregation and figures

After the per-model runs have written their `<prefix>_outputs/` folders,
`aggregate` builds the cross-model metric tables (MRR, Hit@*k*, top-1
accuracy, margins, paired social-preamble effects with bootstrap CIs,
generation–geometry concordance, and the UMAP trustworthiness sweep) and
renders the figures. `visualize` renders the per-board heatmaps and 2D
projections. Both require the optional plotting stack: `pip install -e ".[viz]"`.

### Remote execution

GPU stages can also be driven from a terminal, through a job queue that lives in
the same Drive folder as the run outputs. This removes the per-run notebook
editing: the model, sample size, and conditions travel in the job, not in a cell.

Open `notebooks/00_runner.ipynb` in Colab, select an A100 runtime, and run all
cells. The final cell blocks, polling `MyDrive/Codenames-Research/_jobs` for
work. It exits after 30 idle minutes so an unused session stops consuming
compute units, and reports the GPU it actually received — jobs submitted with
`--expect-gpu` are refused before touching data if the session came up on
something else.

From a local checkout with the client extra installed (`pip install -e ".[remote]"`):

```bash
codenames-experiment job-submit --git-ref probing --expect-gpu A100 \
    -- lens-extract --model mistral --full --conditions no_social
codenames-experiment job-status --watch
codenames-experiment job-logs   --job <job_id> --tail 40
codenames-experiment job-cancel --job <job_id>
codenames-experiment job-sync   --models mistral --skip-vectors
```

Only whitelisted subcommands may be executed by a runner (`run`, `lens-extract`,
`lens-tune`, `doctor`, `sanity`, `preflight`, `validate`, `compare`, and the GPU
stages of the causal tier: `causal-extract`, `causal-scan`, `causal-patch`,
`causal-steer`, `causal-pilot`): the queue is a folder in a personal Drive, and
must not become a general remote-execution channel into it. Nothing is run
through a shell. The list lives in `codenames/remote/protocol.py`
(`ALLOWED_SUBCOMMANDS`); offline steps such as `lens-apply`, `lens-analyze`,
`causal-analyze` and `aggregate` are deliberately absent and run locally.

`job-sync` mirrors `<prefix>_outputs/` from Drive into `output/`, skipping files
whose checksums already match. `--skip-vectors` omits the multi-GB `.npz`/`.npy`
artifacts; since `codenames/viz` and the `boards`/`trust`/`examples` aggregate
steps require them, that flag is for iteration only, never a final pull.

## After the thesis

The thesis found that hint-to-target similarity in the causal decoders peaks
early in the stack and then collapses toward the output. Followed through all
layers, the similarity curve of each decoder has two peaks of nearly equal
top-1 accuracy, one early and one late. The follow-up study asks two
questions of those peaks.

**When is the answer available?** The lens (above) reads whether the target
is decodable at the position that emits the answer, and activation patching
(`codenames/causal/`) measures which positions and layers carry it. Patching
uses counterfactual pairs: the hint is replaced by a donor hint of equal token
length whose own target is a different word on the same board, and states are
copied from the clean run into the corrupted one (sufficiency) or the other
way (necessity), at every layer and for every role in the prompt: the hint,
each candidate, the list and question scaffolding, the last prompt token, the
generated tokens and the answer position. A count-matched random-position
baseline gives the null. Effects are shares of the clean-minus-corrupted logit
difference.

**Does the model use the similarity?** `causal-steer --intervention equalise`
rotates the candidate states at a chosen layer so that every candidate has the
same cosine to the hint, leaving each state's norm unchanged, and compares the
change in the logit difference against a control that moves the states by the
same amount without changing any cosine. Arms `swap` and `hold_target`
exchange two angles or keep the target's angle fixed. `--cumulative` re-applies
the rotation at every layer from the chosen one onward, and every run records
whether the equalised similarities stay equal in the layers that follow.
`python -m codenames.analysis.equalise_summary` turns the outputs into the
reported numbers with turn-level bootstrap intervals.

Status (December 2026): geometry and lens are complete for Mistral, Qwen and
Llama; the patching grids are complete for Mistral and Qwen; the single-layer
rotation is complete for Mistral. The rotation on Qwen and Llama, the
cumulative rotation, and patching of the remaining prompt positions are
running. A replication on a second word-association corpus is designed
(`codenames/data_swow.py`) but not yet run.

## Mapping the thesis to the code

| Thesis section | Implemented in |
|---|---|
| Ch. 4 — The Codenames Duet task and per-turn unit | `data.py` |
| §5.3 — Turn sampling and prompt construction | `data.py`, `prompts.py` |
| §5.4 — Hidden state extraction and pooling | `extraction.py`, `spans.py` |
| §5.5 — Geometric metrics (margin, adjusted margin) | `extraction.py`, `sanity.py` |
| §5.6.1 — Cosine-rank metrics | `extraction.py`, `sanity.py` |
| §5.6.2 — Positional confound diagnostics | `extraction.py`, `sanity.py` |
| §5.6.3 — Between-condition diagnostics | `loop.py` |
| §5.6.4 — Projection trustworthiness | `analysis/trust.py`, `viz/` |
| §5.7 — Generation–geometry concordance | `generation.py`, `sanity.py` |
| §5.2 — The model suite | `models/` |

## Environment

`transformers` is pinned (`==4.48.0`); `torch`, `numpy` and `pandas` are
floors (`torch>=2.5.1`, `numpy>=2.0.2`, `pandas>=2.2.2`), because Colab's image
moved past the exact versions the thesis runs used (`torch` 2.5.1, `numpy`
2.0.2) and those wheels no longer install there. `codenames-experiment doctor`
reports what is installed. The
plotting stack is an optional `[viz]` extra so the extraction path stays light.
The reported runs used Python 3.10 on a single NVIDIA A100.

```bash
pip install -e .          # extraction + analysis tables
pip install -e ".[viz]"   # plus figures and projections
pip install -e ".[lens]"  # plus the tuned-lens training corpus
pip install -e ".[remote]" # plus the Drive job-queue client
```

Tests: `python -m pytest tests`.

## License

MIT, see `LICENSE`. The CULTURAL CODES dataset \[Shaikh et al., 2023\] is not
redistributed here and is subject to its own licensing terms.
