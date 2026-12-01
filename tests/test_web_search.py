from data_source import web_search
from data_source.web_search import WebSearchSource


def test_tavily_search_uses_configured_timeout_and_preserves_documents(monkeypatch):
    class FakeClient:
        def __init__(self):
            self.call = None

        def search(self, **kwargs):
            self.call = kwargs
            return {
                "results": [
                    {
                        "title": "RAG overview",
                        "url": "https://example.test/rag",
                        "content": "Retrieval augmented generation uses retrieved evidence.",
                    }
                ]
            }

    client = FakeClient()
    monkeypatch.setattr(web_search, "TavilyClient", lambda api_key: client)
    source = WebSearchSource(api_key="test-key", top_k=2, request_timeout=4.5)

    documents = source.retrieve("What is RAG?")

    assert client.call["query"] == "What is RAG?"
    assert client.call["max_results"] == 2
    assert client.call["timeout"] == 4.5
    assert len(documents) == 1
    assert documents[0].metadata == {
        "source": "web_search",
        "title": "RAG overview",
        "url": "https://example.test/rag",
        "published_date": None,
    }
    assert source.last_error is None


def test_tavily_failure_is_sanitized_and_recorded(capsys, monkeypatch):
    class FakeClient:
        def search(self, **kwargs):
            raise RuntimeError("credential-value-must-not-be-logged")

    client = FakeClient()
    monkeypatch.setattr(web_search, "TavilyClient", lambda api_key: client)
    source = WebSearchSource(api_key="test-key")

    assert source.retrieve("What is RAG?") == []
    assert source.last_error == {"type": "RuntimeError", "status": None}
    output = capsys.readouterr().out
    assert "RuntimeError" in output
    assert "credential-value-must-not-be-logged" not in output


def test_missing_tavily_key_is_reported_without_exposing_a_value(monkeypatch, capsys):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    source = WebSearchSource()

    assert source.client is None
    assert source.retrieve("query") == []
    assert source.last_error == {"type": "MissingAPIKey", "status": None}
    output = capsys.readouterr().out
    assert "TAVILY_API_KEY is not set" in output
    assert "test-key" not in output


def test_web_retriever_keeps_sanitized_errors_from_both_providers():
    from src.retrieval.web import WebRetriever

    class FailedProvider:
        def __init__(self, error_attr, error_value):
            setattr(self, error_attr, error_value)

        def retrieve(self, query):
            return []

    tavily = FailedProvider(
        "last_error", {"type": "ConnectionError", "status": None}
    )
    wikipedia = FailedProvider(
        "last_errors", [{"type": "ConnectionError", "status": None}]
    )
    retriever = WebRetriever(web_search=tavily, wikipedia=wikipedia)

    assert retriever.retrieve("query") == []
    assert retriever.last_errors == [
        {"provider": "Tavily", "type": "ConnectionError", "status": None},
        {"provider": "Wikipedia", "type": "ConnectionError", "status": None},
    ]
