import os
from typing import List, Optional

from langchain_core.documents import Document
from tavily import TavilyClient


class WebSearchSource:
    """Search the web and return results as LangChain Documents."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        top_k: int = 5,
        search_depth: str = "basic",
        request_timeout: float = 15.0,
    ):
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        self.top_k = top_k
        self.search_depth = search_depth
        self.request_timeout = request_timeout
        self.client = None
        self.last_error = None

        if not self.api_key:
            self.last_error = {"type": "MissingAPIKey", "status": None}
            print("TAVILY_API_KEY is not set; web search will return no results.")
            return

        try:
            self.client = TavilyClient(api_key=self.api_key)
        except Exception as exc:
            self.last_error = self._error_details(exc)
            print(f"Tavily client init failed: {self._error_summary(self.last_error)}")

    @staticmethod
    def _error_details(exc: Exception) -> dict:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None) or getattr(exc, "status_code", None)
        return {"type": type(exc).__name__, "status": status}

    @staticmethod
    def _error_summary(error: dict) -> str:
        status = error.get("status")
        suffix = f" (HTTP {status})" if status is not None else ""
        return f"{error.get('type', 'ProviderError')}{suffix}"

    def retrieve(self, query: str) -> List[Document]:
        """Search the web and return results as LangChain Documents."""

        if self.client is None:
            if self.last_error is None:
                self.last_error = {"type": "ClientUnavailable", "status": None}
            return []

        try:
            response = self.client.search(
                query=query,
                max_results=self.top_k,
                search_depth=self.search_depth,
                timeout=self.request_timeout,
            )
        except Exception as exc:
            self.last_error = self._error_details(exc)
            print(f"Tavily request failed: {self._error_summary(self.last_error)}")
            return []

        if not isinstance(response, dict):
            self.last_error = {"type": "InvalidResponse", "status": None}
            return []

        self.last_error = None

        documents: List[Document] = []

        for result in response.get("results", []) or []:
            if not isinstance(result, dict):
                continue
            title = result.get("title", "")
            content = result.get("content") or ""
            url = result.get("url", "")

            if not content.strip():
                continue

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": "web_search",
                        "title": title,
                        "url": url,
                        "published_date": result.get("published_date"),
                    },
                )
            )

        return documents
