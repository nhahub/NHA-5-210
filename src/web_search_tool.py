"""Optional external search via Tavily or Serper's HTTP APIs."""

import logging
import os

import requests
from langchain_core.documents import Document

from .config import GEMINI_MODEL
from .sql_tool import ToolResult

logger = logging.getLogger(__name__)


def _to_documents(items: list[dict], text_key: str, url_key: str, max_results: int) -> list[Document]:
    return [
        Document(
            page_content=str(item.get(text_key, "")),
            metadata={
                "source": f"web:{item.get(url_key, '')}",
                "title": str(item.get("title", "")),
            },
        )
        for item in items[:max_results]
        if item.get(url_key) and item.get(text_key)
    ]


class WebSearchTool:
    """Fetch public web results without requiring an extra SDK."""

    name = "web_search"

    def run(self, question: str, max_results: int = 4) -> ToolResult:
        tavily_key = os.getenv("TAVILY_API_KEY")
        serper_key = os.getenv("SERPER_API_KEY")
        google_key = os.getenv("GOOGLE_API_KEY")
        if not tavily_key and not serper_key and not google_key:
            message = "External web search is unavailable because no search API key is configured."
            logger.warning(message)
            return ToolResult(self.name, [Document(
                page_content=message,
                metadata={"source": "web:unavailable"},
            )], None)

        try:
            if tavily_key:
                response = requests.post(
                    "https://api.tavily.com/search",
                    json={"api_key": tavily_key, "query": question, "max_results": max_results},
                    timeout=15,
                )
                response.raise_for_status()
                results = response.json().get("results", [])[:max_results]
                documents = _to_documents(results, "content", "url", max_results)
            elif serper_key:
                response = requests.post(
                    "https://google.serper.dev/search",
                    headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                    json={"q": question, "num": max_results},
                    timeout=15,
                )
                response.raise_for_status()
                results = response.json().get("organic", [])[:max_results]
                documents = _to_documents(results, "snippet", "link", max_results)
            else:
                model = GEMINI_MODEL.removeprefix("models/")
                response = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    params={"key": google_key},
                    json={
                        "contents": [{"parts": [{"text": question}]}],
                        "tools": [{"google_search": {}}],
                    },
                    timeout=20,
                )
                response.raise_for_status()
                candidate = response.json().get("candidates", [{}])[0]
                parts = candidate.get("content", {}).get("parts", [])
                grounded_text = "\n".join(
                    str(part["text"])
                    for part in parts
                    if isinstance(part, dict) and part.get("text")
                )
                chunks = candidate.get("groundingMetadata", {}).get(
                    "groundingChunks", []
                )
                documents = []
                if grounded_text:
                    for chunk in chunks:
                        web = chunk.get("web", {}) if isinstance(chunk, dict) else {}
                        uri = web.get("uri")
                        if not uri:
                            continue
                        documents.append(Document(
                            page_content=grounded_text,
                            metadata={
                                "source": f"web:{uri}",
                                "title": str(web.get("title", "")),
                            },
                        ))
                        if len(documents) >= max_results:
                            break
                    if not documents:
                        documents = [Document(
                            page_content=grounded_text,
                            metadata={
                                "source": "web:google_search",
                                "title": "Google Search Grounding",
                            },
                        )]
            return ToolResult(self.name, documents, None)
        except Exception as exc:
            logger.warning("Web search request failed: %s", exc)
            return ToolResult(self.name, [], None)
