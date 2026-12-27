"""The similarity inside and outside the candidates' unembedding directions.

The second similarity peak forms as the answer becomes readable. One account
of it is that the hint's state and the target's state both come to point
along the directions the model writes its answer in, which raises their
cosine without the model using that cosine. This module splits every pooled
state into its component in the span of the board words' unembedding
directions and the remainder, and names the closest candidate in each part,
so the similarity curve can be redrawn with those directions removed.

A direction is the unembedding row of a candidate's first token as the
residual stream sees it: the row scaled by the final norm's gain, since the
logit is ``W_U (g * h / rms(h))``. The control removes as many directions of
other tokens, drawn per turn.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .geometry import cosine_to
from .patch import _final_norm


def unembedding_basis(model, token_ids: Sequence[int]) -> np.ndarray:
    """Orthonormal columns spanning the given tokens' unembedding directions."""
    weight = model.get_output_embeddings().weight
    rows = weight[list(token_ids)].detach().double().cpu().numpy()
    gain = getattr(_final_norm(model), "weight", None)
    if gain is not None:
        rows = rows * gain.detach().double().cpu().numpy()
    u, s, _ = np.linalg.svd(rows.T, full_matrices=False)
    return u[:, s > 1e-8 * s.max()] if s.size and s.max() > 0 else u[:, :0]


def _closest(hint: np.ndarray, candidates: Dict[str, np.ndarray]) -> str:
    cos = cosine_to(candidates, hint)
    return max(cos, key=cos.get)


def _share(v: np.ndarray, basis: np.ndarray) -> float:
    """Fraction of the squared norm of ``v`` inside the basis."""
    total = float(np.dot(v, v))
    return float(np.sum((basis.T @ v) ** 2) / total) if total > 0 else float("nan")


def split_rows(model, cache, hint_span: Tuple[int, int], spans: Dict[str, Tuple[int, int]],
               table: Dict[str, List[int]], *, row_id: int, seed: int) -> List[Dict[str, object]]:
    """One row per layer of one turn's clean run.

    ``closest_full`` is the closest candidate to the hint by cosine, as in the
    similarity curve; ``closest_sub`` and ``closest_rest`` are the same pick
    with the hint and every candidate projected onto the unembedding span and
    onto its complement; ``closest_ctrl`` removes the control span instead.
    """
    ids = sorted({t for word in spans for t in table.get(word, [])})
    basis = unembedding_basis(model, ids)
    vocab = int(model.get_output_embeddings().weight.shape[0])
    rng = np.random.default_rng([int(seed), int(row_id)])
    pool = np.setdiff1d(np.arange(vocab), ids)
    control = unembedding_basis(model, rng.choice(pool, size=len(ids), replace=False).tolist())

    rows = []
    for layer, state in enumerate(cache):
        hidden = state[0]
        hint = hidden[hint_span[0]:hint_span[1]].mean(0).double().cpu().numpy()
        cands = {w: hidden[lo:hi].mean(0).double().cpu().numpy()
                 for w, (lo, hi) in spans.items() if hi > lo}

        def inside(v, q):
            return q @ (q.T @ v)

        rows.append({
            "row_id": int(row_id), "layer": int(layer), "n_directions": int(basis.shape[1]),
            "closest_full": _closest(hint, cands),
            "closest_sub": _closest(inside(hint, basis),
                                    {w: inside(v, basis) for w, v in cands.items()}),
            "closest_rest": _closest(hint - inside(hint, basis),
                                     {w: v - inside(v, basis) for w, v in cands.items()}),
            "closest_ctrl": _closest(hint - inside(hint, control),
                                     {w: v - inside(v, control) for w, v in cands.items()}),
            "share_hint": _share(hint, basis),
            "share_candidates": float(np.mean([_share(v, basis) for v in cands.values()])),
            "share_hint_ctrl": _share(hint, control),
        })
    return rows
