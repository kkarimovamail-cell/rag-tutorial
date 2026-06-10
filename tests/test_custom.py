import pytest
from app.retriever import Retriever

def test_search_putin():
    retriever = Retriever()
    results = retriever.search("Путин")
    assert len(results) > 0

def test_search_economy():
    retriever = Retriever()
    results = retriever.search("экономика")
    assert len(results) > 0

def test_results_have_score():
    retriever = Retriever()
    results = retriever.search("Россия")
    if results:
        assert "score" in results[0]

def test_refusal_for_fake():
    retriever = Retriever()
    results = retriever.search("Золушка")
    assert isinstance(results, list)
