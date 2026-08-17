"""Unit tests for BM25 re-ranking (no infra needed)."""

from user_chat_memory.retrieval.bm25 import bm25_ranking, default_tokenizer


def test_tokenizer_lowercases_and_splits_words():
    assert default_tokenizer("Hello, WORLD! 42") == ["hello", "world", "42"]


def test_lexically_matching_doc_ranks_first():
    docs = [
        "User enjoys hiking in the mountains",
        "User prefers concise answers",
        "User is allergic to peanuts",
    ]
    # "allergic" is distinctive to doc 2 (BM25 does no stemming, so the query
    # term must actually appear in the target document).
    order = bm25_ranking("is the user allergic to anything", docs)
    assert order[0] == 2  # the peanut-allergy doc


def test_empty_documents():
    assert bm25_ranking("anything", []) == []


def test_no_query_overlap_preserves_input_order():
    docs = ["alpha beta", "gamma delta"]
    # No query term appears in any doc -> all-zero scores -> stable input order.
    assert bm25_ranking("zzz qqq", docs) == [0, 1]
