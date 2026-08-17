"""BM25 lexical re-ranking of the vector-search candidate pool.

Per the retrieval design, Postgres returns a candidate pool by vector similarity,
then we score those *same* candidates lexically with BM25 (a Python lib) and fuse
the two rankings. This module produces the lexical ranking.

The BM25 corpus is the candidate pool itself, so no global term statistics are
kept in the database — keeping the store simple and the re-rank self-contained.
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

from rank_bm25 import BM25Okapi

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def default_tokenizer(text: str) -> list[str]:
    """Lowercase word tokenizer. Swap in your own for stemming/stopwords."""
    return _WORD_RE.findall(text.lower())


def bm25_ranking(
    query: str,
    documents: Sequence[str],
    tokenizer: Callable[[str], list[str]] = default_tokenizer,
) -> list[int]:
    """Rank ``documents`` against ``query`` by BM25, best first.

    Returns the document *indices* ordered from most to least relevant. Ties and
    all-zero scores keep the input order (BM25 can score everything 0 when no
    query term appears in the pool), so the vector ranking still carries weight
    through fusion.
    """
    if not documents:
        return []

    tokenized_docs = [tokenizer(doc) for doc in documents]
    bm25 = BM25Okapi(tokenized_docs)
    scores = bm25.get_scores(tokenizer(query))

    # Stable sort by descending score; index is the tie-breaker (preserves order).
    return sorted(range(len(documents)), key=lambda i: (-scores[i], i))
