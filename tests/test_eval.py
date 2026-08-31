import json
import pytest
from pathlib import Path

from src.config import DATA_DIR
from src.eval import evaluate_retrieval, EVAL_SET_PATH


def test_evaluate_retrieval_metrics_calculation():
    """Unit test for evaluate_retrieval metric logic using mock search."""
    eval_items = [
        {"id": "1", "question": "q1", "pmid": "100"},
        {"id": "2", "question": "q2", "pmid": "200"},
    ]

    mock_search_results = {
        "q1": [{"meta": {"pmid": "100"}}, {"meta": {"pmid": "999"}}],  # Rank 1 -> Hit@1, RR=1.0
        "q2": [{"meta": {"pmid": "888"}}, {"meta": {"pmid": "777"}}, {"meta": {"pmid": "200"}}],  # Rank 3 -> Hit@3, RR=1/3
    }

    def mock_search(query, k=10):
        return mock_search_results.get(query, [])

    # Patch search in eval module dynamically
    import src.eval as eval_mod
    original_search = eval_mod.search
    eval_mod.search = mock_search

    try:
        metrics, details = evaluate_retrieval(eval_items)
        assert metrics["total_questions"] == 2
        assert metrics["hit_at_1"] == 0.5  # 1 out of 2 (50%)
        assert metrics["hit_at_3"] == 1.0  # 2 out of 2 (100%)
        assert metrics["hit_at_5"] == 1.0
        assert metrics["hit_at_10"] == 1.0
        # MRR: (1.0 + 1/3) / 2 = (1.333333...) / 2 = 0.6667
        assert metrics["mrr"] == 0.6667
    finally:
        eval_mod.search = original_search


def test_eval_set_structure():
    """Verify eval_set.json exists and contains valid structure."""
    assert EVAL_SET_PATH.exists(), f"{EVAL_SET_PATH} does not exist"
    with open(EVAL_SET_PATH, encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, list)
    assert len(data) == 50
    first = data[0]
    assert "id" in first
    assert "question" in first
    assert "pmid" in first
    assert "contexts" in first
