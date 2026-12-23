"""Every explanation in the workbench, in one place.

Wording and numbers follow the ICML 2027 draft (sections 2-7 and the appendix)
and its ledger NUMBERS.md. Markdown with MathJax ($...$ inline, $$...$$ display).
Numbers quoted here are the paper's; panels that show data never quote them.
"""

QUESTION = """
A layer at which related words are most similar is often read as the layer where a model
processes their relation. That reading makes two assumptions: that the model **has its answer**
at that depth (timing), and that it **uses the similarity** to reach it (use). This workbench lets
you examine both on Codenames Duet, board by board and layer by layer, in Mistral-7B-Instruct,
Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct.

The model plays the guesser: it reads a one-word hint and 11 to 21 board words and names the word
the hint points at. The **target** is the word the human clue-giver intended; the model's
**answer** is the word it generates, which may or may not be a target.
"""

PIPELINE = """
Each turn is a prompt (the hint, the board words in alphabetical order, a question) inside the
model's chat template, followed by the model's own greedy answer fed back token by token. One
forward pass gives a residual state for every token at every layer. Four measurements read or
change those states:

1. **Proximity**: cosine between the hint's and each candidate's mean-pooled state. Gives $g(\\ell)$,
   the fraction of turns on which the nearest candidate is a target.
2. **Lens at the output position**: the state at $p_{\\text{read}}$, the token whose next-token
   distribution produces the answer, unembedded at every layer. Gives $L(\\ell)$.
3. **Patching**: one clean state at one (layer, role) copied into a run whose hint was swapped for a
   donor's. Gives $e(\\ell,\\rho)$, the share of the logit difference that returns.
4. **Rotation**: the candidate states turned so that every cosine to the hint is equal, against a
   control that moves them as far without changing a cosine. Gives the percentage of the logit
   difference removed.
"""

HOW_TO_USE = """
* **Board workbench**: pick a model and a board (search by hint or by any board word, or press
  *random interesting board*). The tiles show the board; the layer slider at the top drives every
  panel. Press play to sweep through depth, or focus the slider and use the arrow keys.
* **Method pages**: what each measurement is, why it was built that way, what it can and cannot
  show, its aggregate result, and a toy you can play with.
* **Results**: the aggregate curves of all models side by side.
* The address bar keeps the page, model, board and layer, so a link reopens the same view.
"""

GLOSSARY = [
    ("Turn / board", "One clue-giving turn of the CULTURAL CODES corpus: a hint and the board words "
                     "(targets, words to avoid, neutral words). 7,703 turns; 6,212 have a single target."),
    ("Target", "A word the human clue-giver intended, as labelled in the corpus."),
    ("Answer", "The word the model generates (first whole-word candidate in its output)."),
    ("Candidate", "Any board word in the prompt's list. Candidates are listed alphabetically."),
    ("Layer ℓ", "Index of the residual stream state; ℓ = 0 is the embedding output. Mistral and Llama "
                "have 32 layers (33 states), Qwen 28 (29 states)."),
    ("Mean pooling", "The state of a word is the mean of its tokens' states at that layer."),
    ("g(ℓ)", "Fraction of turns on which the candidate with the highest cosine to the hint is a target."),
    ("First / second peak, trough", "The two maxima of g(ℓ) (Mistral 5 and 23, Qwen 9 and 22, Llama 5 and 22) "
                                    "and the minimum between them."),
    ("p_read (output position)", "The token before the answer word begins; its next-token distribution "
                                 "produces the answer. For Qwen and Llama it is almost always the last "
                                 "prompt token; Mistral usually writes a sentence first."),
    ("Logit lens", "The state at a layer passed through the final norm and the unembedding, read as if it "
                   "were the last layer."),
    ("Tuned lens", "The same, after a per-layer affine map trained to match the final layer's logits on "
                   "generic text. A check on the raw lens; the two bias emergence in opposite directions."),
    ("L(ℓ)", "Fraction of parseable turns on which the lens at p_read ranks a target first among the "
             "candidates."),
    ("Donor", "Another turn on the same board whose own target is a different word; its hint replaces "
              "this turn's hint in the counterfactual prompt (same token length)."),
    ("LD (logit difference)", "logit(target) − logit(donor's target) at p_read, first subwords."),
    ("e(ℓ, ρ)", "Share of the clean-minus-corrupt LD that a patch restores (or, in reverse, removes)."),
    ("Restoring / removing", "Restoring (denoise, sufficiency): clean state written into the corrupted run. "
                             "Removing (noise, necessity): corrupted state written into the clean run."),
    ("Role ρ", "A set of token positions: the hint's tokens, the target's or the donor's candidate span, the "
               "last prompt token, p_read alone, the generated tokens before p_read, the whole generated span."),
    ("Equalise", "Rotate each candidate's pooled state in its plane with the hint so every cosine equals "
                 "the pool mean; norms kept, hint untouched. α scales the move."),
    ("Displacement-matched control", "Move each candidate by the same distance in a direction orthogonal "
                                     "to the hint, so no cosine changes."),
    ("Swap / hold target", "Swap gives the target the donor's cosine and vice versa; hold target equalises "
                           "every candidate except the target."),
    ("Cumulative", "Equalise re-imposed at every layer from ℓ onward, instead of at ℓ only."),
    ("Persistence", "After a single-layer equalise, how much of the cosines' spread the next layers rebuild."),
    ("Available at the output position", "The paper's term: at that layer the lens ranks a target first more "
                                         "often than the null level, and patching p_read alone restores at "
                                         "least half of LD."),
]

MOCK_BANNER = ("Mock data: the real bundle (app/data/, built by `make app-data`) was not found, so every "
               "number on this screen is synthetic. Aggregate curves imitate the published shapes; per-board "
               "values are generated. Do not quote them.")

# ---------------------------------------------------------------------------
# Workbench panels: (what am I looking at, how to read the numbers)
# ---------------------------------------------------------------------------
PANEL = {
    "tiles": (
        "The board as the model sees it, in prompt order (alphabetical). Each tile is shaded by its cosine "
        "to the hint at the selected layer, relative to the board's other words.",
        """
* **Blue frame**: a human target. **Vermillion frame**: the donor's target (the word the
  counterfactual hint points at; only for turns in the patching sample). **◆ model**: the model's answer.
* Shading is the cosine minus the pool mean at this layer, so the darkest tile is the nearest word.
  Raw cosines rise and fall with depth for all words together (anisotropy), so absolute values say
  little; the rank within the board is what $g(\\ell)$ uses.
* The number in each tile is the word's rank by cosine at this layer (1 = nearest to the hint).
""",
    ),
    "bar": (
        "Every candidate's cosine to the hint at the selected layer, sorted. This is the measurement the "
        "similarity curve g(ℓ) is built from: g(ℓ) asks only whether the top bar is a target.",
        """
* The cosine is between the **mean-pooled** hint span and the mean-pooled candidate span, at the same layer.
* The dashed line is the pool mean: equalising the cosines (Rotation tab) moves every bar to it.
* No component of the model computes this cosine; it is a measurement made by the analyst.
* Hover a bar for its exact cosine and rank.
""",
    ),
    "heatmap": (
        "All candidates (rows, prompt order) at every layer (columns). The orange frame is the selected layer.",
        """
* *Centred* colour (default) subtracts each layer's pool mean, which removes the common rise and fall of
  all cosines with depth and leaves the board's internal structure. Switch to raw cosine to see the
  anisotropy itself.
* Coloured row labels: targets (blue) and the donor's target (vermillion); ◆ marks the model's answer.
* A target row that is red at both peaks and pale in the trough is the board-level version of the
  double-humped curve.
""",
    ),
    "rank": (
        "Top: where this board's target ranks by cosine at every layer (1 = nearest). Bottom: the same "
        "question over all turns, g(ℓ), with the two peaks dotted.",
        """
* With several targets, the best-ranked one counts, as in $g(\\ell)$.
* The bottom curve is a fraction of turns; the top is one turn's rank. A board can follow the curve
  closely or not at all; the paper's claims are about the curve.
* The dashed grey line is the random-init model, the chance level for boards of this size (about 0.07).
""",
    ),
    "angles": (
        "Each candidate placed at its exact angle to the hint (arccos of the cosine) at the selected layer. "
        "Angle to the hint is the one thing a cosine ranking depends on.",
        """
* The hint lies along 0°. A candidate nearer to it in angle has the higher cosine. Because hidden states
  are anisotropic, every candidate usually sits at a similar, wide angle; *zoomed* shows only the board's
  range of angles (the hint then lies below the wedge), *from the hint* shows the full sector from 0°.
* Radial distance only separates the labels (fixed per word); it carries no data.
* Angles between candidates are not shown and are not part of the measurement. The sector is fixed
  for this board so the view does not jump when the layer changes.
""",
    ),
    "projection": (
        "The hint (star) at the centre and every candidate at a distance equal to its angle to the hint, at the "
        "selected layer. Only boards whose full vectors were stored have this map (a 100-board canonical "
        "subsample).",
        """
* **Distance from the centre is exact**: it is the angle to the hint, arccos of the cosine, in degrees
  (dotted rings every 15°). The nearest point is the candidate the cosine ranks first.
* **Direction around the centre is approximate**: it is each candidate's part orthogonal to the hint,
  projected on that part's two main axes; the share of that spread the two axes keep is printed on top.
  Distances *between* candidates are therefore not meaningful.
* Each layer's frame is turned to match the previous layer's, and the axes are fixed for the board, so
  movement while you play through the layers is real movement in angle.
""",
    ),
    "lens_rank": (
        "Top: the target's rank among the candidates when the state at p_read is read through the raw and "
        "the tuned lens, layer by layer, with its rank by cosine in grey for comparison. Bottom: the "
        "all-turn lens curve L(ℓ) and the similarity curve g(ℓ).",
        """
* The lens reads the **output position** $p_{\\text{read}}$, the token before the answer word. The cosine reads
  the hint and candidate spans. They are measured at different positions on purpose: the question is
  whether the answer has reached the position that produces it.
* Readout is restricted to the candidates: each candidate's score is the logit of its first subword
  (maximum over the word's surface variants).
* At the final layer the raw lens **is** the model's output, so agreement there is a calibration check,
  not a finding.
* Null level: the shuffled-label 97.5th percentile (dotted), about 0.08, and for Qwen a random-init
  copy of the model read the same way (dashed).
""",
    ),
    "lens_slope": (
        "At the selected layer: each candidate's rank by cosine (left) joined to its rank by the lens at "
        "p_read (right). Crossing lines mean the two measurements disagree about this board.",
        """
* Right-hand labels give the lens's probability over the board's candidates (softmax of the restricted logits).
* Early layers usually show a scrambled right column: the output position does not yet hold the answer,
  whatever the cosines say.
* Switch raw / tuned to compare the two lenses at the same layer.
""",
    ),
    "prompt": (
        "The clean prompt and the counterfactual prompt, token by token, coloured by patching role. They "
        "differ only in the hint (and, for Mistral, in the quoted hint inside the generated sentence).",
        """
* The donor is another turn on the same board whose own target is a different word; its prompt is
  chosen to have the same token length, so the corrupted run is a valid run for another answer.
* $p_{\\text{read}}$ (green) is where the logit difference is read. The answer word itself follows it.
* Roles shown in grey (scaffolding, question, other candidates, prefix) were patched only in the removing
  direction, and only in Mistral; the prefix was never patched.
""",
    ),
    "grid": (
        "This turn's effect e for every role (rows) at every layer (columns), in the chosen direction.",
        """
* Restoring: $e = (\\mathrm{LD}_{\\text{patched}} - \\mathrm{LD}_{\\text{corrupt}})/(\\mathrm{LD}_{\\text{clean}} - \\mathrm{LD}_{\\text{corrupt}})$;
  1 means the patch brings the full clean answer back. Removing: the share of LD the corrupted state
  takes away from the clean run.
* Per-turn effects are ratios and are noisy: a small denominator (a turn on which the model barely
  prefers the target) makes them swing far outside [0, 1]. The colour is clipped at ±1; hover for the
  exact value. Aggregate claims are means over about 1,450 turns.
* At the last layer patching p_read is the output itself (e = 1 by construction).
""",
    ),
    "curves": (
        "This turn's e by layer for the selected roles (thin lines) over the mean across all patched turns "
        "(thick, faint).",
        """
* The paper's reading: the hint's tokens carry the effect early, p_read late; a single candidate span
  carries little on its own.
* Effects are compared within a role across depth, because roles differ in token count.
""",
    ),
    "ld": (
        "How e is computed for this turn at the selected layer and role, with its actual logit differences.",
        """
* $\\mathrm{LD} = \\text{logit(target)} - \\text{logit(donor's target)}$ at $p_{\\text{read}}$, in logits.
* Both words are human-labelled targets (this turn's and the donor's), so on turns where the model's answer
  is neither, LD_clean can be small or negative and e becomes unstable.
""",
    ),
    "rot_arms": (
        "This turn's share of the logit difference removed when the cosines are changed at one layer only, "
        "for each arm, at every layer.",
        """
* Effect $= (\\mathrm{LD}_{\\text{clean}} - \\mathrm{LD}_{\\text{intervened}})/(\\mathrm{LD}_{\\text{clean}} - \\mathrm{LD}_{\\text{corrupt}})$,
  in percent; positive means the intervention moved the output toward the donor's target.
* The aggregate is a **ratio of sums** over turns, not a mean of these per-turn ratios, which keeps
  turns with a tiny denominator from dominating.
* Expect small numbers: in the paper equalising at one layer removes at most 2.1% (Mistral) and 3.0%
  (Qwen) of LD on average.
""",
    ),
    "rot_angles": (
        "Every candidate's angle to the hint at the selected layer, before (hollow) and after (filled) the chosen "
        "arm; arrows show the move. Target and donor's target are on top.",
        """
* The axis is zoomed to the angles involved; the hint itself is at 0°.
* Target and donor values come from the rotation run; the other words' "after" is computed from their
  cosines and the arm's rule (equalise: the pool mean; hold target: the mean over the moved words).
* **Equalise** moves every candidate to the pool-mean angle (dashed). **Swap** exchanges the target's and the
  donor's angles. **Hold target** flattens every candidate except the target.
* **Displacement** moves each state as far as equalise would, along a direction orthogonal to the hint, so
  every angle here stays where it was: if this arm changed the output as much as equalise, the effect
  would be about the size of the move, not the angles.
* Rotations happen in the plane of each candidate and the hint, with norms preserved; the displacement is
  added to every token of the candidate's span. The hint is never moved.
""",
    ),
    "rot_persist": (
        "After equalising at one layer only, how much of the spread of the cosines the following layers "
        "rebuild (standard deviation over the board, as a share of the clean run at the same depth).",
        """
* 0% at the rotated layer (all cosines equal); 100% means fully rebuilt.
* A single-layer rotation can change the output only as far as the output depends on the candidate
  states at that layer; later layers also re-create the structure. This is why the cumulative
  intervention (re-imposed at every later layer) exists.
""",
    ),
    "rot_cum": (
        "Share of LD removed when the cosines are held equal at every layer from the start layer onward.",
        """
* Compare with the single-layer arms above. The control moves each candidate, at every layer, exactly
  as far as equalise did, so the two arms differ only in whether the cosines change.
* Held from the first peak, equalise removes several times its single-layer value and far more than the
  control; held from the second peak it removes little more than the control.
""",
    ),
}

# ---------------------------------------------------------------------------
# Method pages
# ---------------------------------------------------------------------------
METHODS = {
    "proximity": dict(
        title="Vector proximity",
        lede="How similar is the hint's state to each candidate's, layer by layer, and how often is the nearest "
             "candidate the intended word?",
        definition=r"""
At layer $\ell$ let $h_\ell$ be the mean of the hidden states over the hint's tokens and $c_\ell$ the mean
over a candidate's tokens. Candidates are ranked by

$$\cos(h_\ell, c_\ell) = \frac{h_\ell \cdot c_\ell}{\lVert h_\ell\rVert\,\lVert c_\ell\rVert},$$

and the similarity curve is the fraction of turns on which the top-ranked candidate is a target:

$$g(\ell) = \frac{1}{N}\sum_{\text{turns}} \mathbf{1}\big[\arg\max_c \cos(h_\ell, c_\ell) \in \text{targets}\big].$$

A standardised separation margin (mean hint-to-target minus mean hint-to-non-target cosine, in units of the
layer's spread of pairwise cosines) corrects for anisotropy.
""",
        why="""
* **Mean pooling** over a word's tokens: words are split into one to four subwords, and the paper's
  geometry tier (inherited from the thesis) pools them the same way for every model.
* **A closed board with a human-labelled target** turns similarity into an accuracy: at every layer we
  can ask whether the nearest word is the intended one.
* **Top-1 rank, plus a standardised margin**: raw cosines are inflated by anisotropy to a degree that
  varies across layers and models, so ranks within a board are compared, and the margin is standardised.
* **Two further random list orders per turn** measure the effect of list position; the double hump does not
  depend on the alphabetical order or on instruction tuning.
""",
        can="""
* Describe where in depth the hint's and the target's representations are most alike.
* Show that the curve has **two peaks of nearly equal top-1 accuracy** (within 0.03 in each model),
  a trough between them and a collapse in the last layers.
""",
        cannot="""
* Say when the model **has** its answer: the measurement is made at the hint and candidate spans, not at
  the position that produces the answer. That is what the lens and patching are for.
* Say whether the model **uses** the similarity: no component of the model computes this cosine. That
  needs an intervention on the angles (the rotation).
""",
        result="""
Mistral: 0.52 at layer 5, 0.18 at layer 12, 0.50 at layer 23, 0.22 at the output. Qwen peaks at 9 and 22,
Llama at 5 and 22. The random-init model stays at about 0.07, the chance level for boards of this size.
The standardised margin has the same two peaks but the second reaches only 0.78 to 0.86 of the first.
""",
        toy="""
Move the candidates' angles and add a **shared direction** to every vector (a crude model of anisotropy).
The shared direction pushes every cosine toward 1 and squeezes their differences, while the ranking can
survive; the standardised margin divides that squeeze back out.
""",
    ),
    "lens": dict(
        title="Logit lens and tuned lens at p_read",
        lede="Can the target be read off the position that produces the model's answer, and from which layer?",
        definition=r"""
Feed the model its own greedy generation and find the token at which the answer word begins; the
**output position** $p_{\text{read}}$ is the token before it. At layer $\ell$ the residual state $x_\ell$ at
$p_{\text{read}}$ is read as

$$\text{raw lens: } \; z_\ell = W_U\,\mathrm{norm}(x_\ell), \qquad \text{tuned lens: } \; z_\ell = W_U\,\mathrm{norm}(A_\ell x_\ell + b_\ell),$$

keeping only the candidates' first-subword logits (maximum over surface variants *word, Word, ␣word, ␣Word*).
The curve $L(\ell)$ is the fraction of parseable turns on which the top candidate is a target.
""",
        why="""
* **$p_{\\text{read}}$, not the last prompt token**: Mistral usually writes a sentence before the answer
  (*The word that best matches the hint "spirit" is "soul"*). Reading at the last prompt token is only valid
  on the 13% of Mistral's turns that open with the answer word, and those are easier.
* **First subword, candidates only**: greedy decoding's first emitted token depends on exactly these logits,
  and restricting to the board turns the readout into the same closed choice as the cosine ranking.
* **Two lenses as a bracket**: the raw lens biases emergence late, the tuned lens early; their agreement
  (within 0.04 in Mistral, 0.03 in Qwen) bounds the bias. The tuned lens was trained on WikiText-103 and
  never saw board data.
* **Nulls**: the random-init model and a shuffled-label control give the chance level (97.5th percentile
  about 0.08).
""",
        can="""
* Show at which depth the target becomes readable at the output position: in all three models the lens
  is at its null level across the first peak and rises as the second peak forms.
* Show that the target is **kept** while similarity collapses in the last layers (Mistral's lens holds at
  0.70, which is its own accuracy on parseable turns).
""",
        cannot="""
* Final-layer agreement with the generated word is a **calibration check**, never a finding: at the last
  layer the raw lens is the output channel.
* A readable target is not a used target, and an unreadable one may still be present in a basis the
  unembedding does not see. Patching tests the first; the tuned lens partly addresses the second.
* Per-turn lens ranks were stored only as aggregates in the main run, so the lens is not compared with
  similarity turn by turn in the paper. The workbench's per-board lens values are recomputed from the
  stored answer-position states with the same readout, for inspection only.
""",
        result="""
Mistral's raw lens ranks a target first on 6–10% of turns through layer 15, then 0.21 at 16, 0.46 at 19,
0.71 at 22, and 0.70 at the output. Qwen stays at the null level through layer 21, reads 0.18 at its second
peak (22) and passes one half at 24. Llama leaves the null level at 16 and reaches one half at its peak
layer 22.
""",
        toy="""
A toy state turns, with depth, from a formatting direction toward *bond*. Early layers also live in a slightly
rotated basis that the final unembedding does not undo (raw lens) but a learned per-layer map does (tuned
lens). Compare the full-vocabulary readout with the candidate-restricted one, and see the tuned lens read the
target earlier.
""",
    ),
    "patching": dict(
        title="Activation patching with a counterfactual donor",
        lede="Which positions, at which layers, carry the target's advantage over a counterfactual word?",
        definition=r"""
For a turn (one with several targets is scored on the first one listed), build a corrupted prompt whose hint is replaced by a **donor** hint from another
turn on the same board, whose own target is a different word, with the same token length. At $p_{\text{read}}$,

$$\mathrm{LD} = \text{logit}(\text{target}) - \text{logit}(\text{donor's target}).$$

Copy the clean residual state at layer $\ell$ and the positions of role $\rho$ into the corrupted run:

$$e(\ell,\rho) = \frac{\mathrm{LD}_{\text{patched}} - \mathrm{LD}_{\text{corrupt}}}{\mathrm{LD}_{\text{clean}} - \mathrm{LD}_{\text{corrupt}}}.$$

The reverse patch writes the corrupted state into the clean run and measures the share removed,
$e_{\text{nec}} = (\mathrm{LD}_{\text{clean}} - \mathrm{LD}_{\text{patched}})/(\mathrm{LD}_{\text{clean}} - \mathrm{LD}_{\text{corrupt}})$.
""",
        why="""
* **A counterfactual donor, not noise**: the corrupted run is a valid run for another answer, so LD is well
  defined at both ends and the patch tests a meaningful contrast (symmetric counterfactual).
* **Same token length**: positions line up one to one between the two runs (all pilot pairs aligned).
* **A share of LD**: a normalised effect can be compared across turns and layers; the denominator averages
  about 17 logits.
* **Within a role, the signed effect of largest magnitude** is kept, so a role's score does not grow with its
  token count; effects are compared within a role across depth and against a **count-matched random-position
  baseline** (at most 0.012 at any layer).
* **Both directions**: restoring (sufficiency) and removing (necessity) mirror each other within 0.06 on the
  hint and $p_{\\text{read}}$ roles, so no backup route restores the answer when the clean state is removed.
""",
        can="""
* Locate the hint's effect: patching only the hint's tokens restores 0.77 of LD at Mistral's first peak and
  0.87 at Qwen's, and decays below one half at layer 9 (Mistral) and 15 (Qwen).
* Show when the answer reaches the output position: $p_{\\text{read}}$ alone restores at most 0.04 through
  layer 15 in Mistral, more than half from layer 19 and 0.83 at 21; in Qwen 0.64 at its peak layer 22.
""",
        cannot="""
* Isolate the **angle**: a patch replaces whole states, which changes the cosine together with everything
  else in them. That is why the rotation exists.
* Explain the trough: roles were patched one at a time, never jointly, and between the peaks no tested role
  restores half of LD. The instruction prefix was never patched; statements are limited to the tested roles.
* Speak for Llama, which was not patched.
""",
        result="""
Mistral ($n$ = 1,454 turns) and Qwen (1,496), width 1. The hint's tokens carry the effect early
and $p_{\\text{read}}$ late; a single candidate span restores at most 0.13 (Mistral) and 0.26 (Qwen), in the
trough.
""",
        toy="""
A toy network in which the hint's information sits at the hint position until a **hand-over layer** and at
$p_{\\text{read}}$ after it. Pick a role and a layer to patch and see what the copied state restores. Move the
hand-over and watch the restoring pattern move with it: this is the logic behind reading the real grid.
""",
    ),
    "rotation": dict(
        title="Rotation: equalising the similarity",
        lede="If the cosines are made equal at one layer, does the output change, and by more than a move of the same "
             "size that leaves the cosines alone?",
        definition=r"""
At layer $\ell$ let $v_h$ be the hint's pooled state and $v_c$ a candidate's. Each $v_c$ is rotated within the
plane spanned by $v_h$ and $v_c$, norm preserved, to the angle whose cosine is

$$\cos'(v_h, v_c) = (1-\alpha)\cos(v_h, v_c) + \alpha\,\overline{\cos},$$

where $\overline{\cos}$ is the board's mean cosine before the intervention. The difference $v_c' - v_c$ is added
to every token of the candidate's span and the forward pass continues. The effect is a **ratio of sums** over turns:

$$\text{removed} = \frac{\sum_t (\mathrm{LD}^{(t)}_{\text{clean}} - \mathrm{LD}^{(t)}_{\text{int}})}{\sum_t (\mathrm{LD}^{(t)}_{\text{clean}} - \mathrm{LD}^{(t)}_{\text{corrupt}})}.$$
""",
        why="""
* **Change the angle and nothing else**: rotation within the hint–candidate plane preserves norms (which the
  next layer norm is sensitive to) and leaves everything orthogonal to both vectors untouched. The hint is
  never moved.
* **The displacement-matched control** moves each candidate exactly as far as equalise did, along a random
  direction orthogonal to both $v_h$ and $v_c$, so no cosine changes. If it reproduced the effect, the effect
  could not be attributed to the angles. (A random direction that was not orthogonalised would perturb the
  cosines a little too.)
* **A dose α**: an effect that grows with α is an effect of the angles, not an artefact of switching
  something on.
* **Swap and hold-target arms** ask whether the output follows the target's cosine specifically.
* **Ratio of sums**: per-turn ratios explode on turns with a tiny denominator.
* **Cumulative and persistence**: a rotation at one layer can change the output only as far as the output
  depends on the candidate states at that layer, and later layers rebuild the structure. Holding the cosines
  equal at every later layer tests use across layers.
""",
        can="""
* Bound the output's dependence on the measured cosine **at one layer**: in Mistral equalising removes at
  most 2.1% of LD (layer 7), 1.68% at the first peak and 0.34% at the second; the control at most 0.12%.
* Show the effect is specific to the angles where it exceeds the control and grows linearly with α.
""",
        cannot="""
* Show use that accumulates over layers, or a relation read from the hint's state or along other directions.
* Be read as "the similarity is unused": at Mistral's first peak equalising removes about as much as
  overwriting **every** candidate span (1.4%), so the small size may say as much about how little the
  candidate states at any single layer matter.
* Follow the model's own answer on turns where it differs from the target (scored on the human target).
""",
        result="""
Mistral (1,468 turns) and Qwen (1,496). Qwen: 3.02% at its first peak (its largest value) and 0.28% at the
second, where the control removes 0.25%. Dose: linear at Mistral's two peaks and Qwen's first; at Qwen's
second it stays within 0.1% of zero up to α = 0.5.
""",
        toy="""
A 3D playground: the hint points up. **Equalise** slides each candidate along its meridian onto the
equal-cosine cone (green). The **control** slides it the same distance around the hint axis, so its angle to
the hint never changes. Drag the view, move α and the candidates, and compare the distances moved and the
cosines in the table.
""",
    ),
}

PENDING = {
    "cum_invalid": "Cumulative rotation: this run's displacement control did not move the candidates as far as "
                   "equalise, so it is not a valid control and is hidden; the matched-control rerun is pending. "
                   "Equalise, swap and hold-target values of that run stand.",
    "cum_text": "The cumulative rotation and persistence results are in §6 and the appendix table of cumulative runs.",
}

RESULTS_NOTES = {
    "geometry": "Similarity peaks twice in every model, at nearly equal top-1 accuracy; dotted lines are each "
                "model's generation accuracy, the solid line the human guessers'.",
    "lens": "At the output position the target is unreadable across the first peak and becomes readable as "
            "the second peak forms; it stays readable while similarity collapses.",
    "patching": "The hint's tokens carry the effect early, p_read late (restoring direction).",
    "rotation": "Equalising the cosines at one layer removes a few percent of LD at most; the matched control "
                "almost nothing.",
    "cumulative": "Equalise re-imposed at every layer from the start layer onward (solid) against equalise at "
                  "the start layer only (pale), beside a control matched layer by layer for distance. Held from "
                  "the first peak it removes several times its single-layer value; held from the second peak, "
                  "little more than the control.",
}
