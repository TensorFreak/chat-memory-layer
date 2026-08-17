"""Unit tests for Reciprocal Rank Fusion (no infra needed)."""

from user_chat_memory.retrieval.fusion import (
    fuse_to_order,
    reciprocal_rank_fusion,
)


def test_agreeing_rankings_keep_top_item_first():
    r1 = ["a", "b", "c"]
    r2 = ["a", "c", "b"]
    assert fuse_to_order([r1, r2])[0] == "a"


def test_item_ranked_high_in_both_beats_item_high_in_one():
    # "x" is 1st in one ranking but absent from the other;
    # "y" is 2nd in both, so its summed RRF score should win.
    r1 = ["x", "y"]
    r2 = ["z", "y"]
    order = fuse_to_order([r1, r2])
    assert order[0] == "y"


def test_score_is_sum_of_reciprocal_ranks():
    scores = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=60)
    # Both items sit at ranks 0 and 1 across the two rankings -> equal scores.
    assert scores["a"] == scores["b"]
    assert scores["a"] == (1 / 60) + (1 / 61)


def test_empty_input():
    assert fuse_to_order([]) == []
    assert reciprocal_rank_fusion([]) == {}


def test_larger_k_flattens_contributions():
    small = reciprocal_rank_fusion([["a", "b"]], k=1)
    large = reciprocal_rank_fusion([["a", "b"]], k=1000)
    # Gap between rank-0 and rank-1 shrinks as k grows.
    assert (small["a"] - small["b"]) > (large["a"] - large["b"])
