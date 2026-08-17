"""Reciprocal Rank Fusion (RRF).

RRF combines several rankings of the same items using only rank *positions*, so
it needs no score normalization and almost no tuning — the reason it's the go-to
default for hybrid (vector + lexical) search.

    score(item) = sum over rankings of  1 / (k + rank)

where ``rank`` is 0-based. A larger ``k`` flattens the contribution of top ranks.
"""

from __future__ import annotations

from typing import Hashable, Sequence, TypeVar

T = TypeVar("T", bound=Hashable)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[T]], k: int = 60
) -> dict[T, float]:
    """Fuse multiple rankings into ``{item: fused_score}``.

    Each entry in ``rankings`` is a sequence of items ordered best-first. Items
    absent from a ranking simply contribute nothing from that source.
    """
    scores: dict[T, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def fuse_to_order(rankings: Sequence[Sequence[T]], k: int = 60) -> list[T]:
    """Return items ordered by descending fused RRF score.

    Ties break by the item's best (lowest) rank across all input rankings, so the
    ordering is deterministic.
    """
    scores = reciprocal_rank_fusion(rankings, k=k)

    best_rank: dict[T, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            if item not in best_rank or rank < best_rank[item]:
                best_rank[item] = rank

    return sorted(scores, key=lambda item: (-scores[item], best_rank[item]))
