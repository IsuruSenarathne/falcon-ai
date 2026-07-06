"""Web search service using Tavily Search API."""
import os
from typing import List

from langchain_tavily import TavilySearch

from app.utils.logger import get_logger, log_execution_time, log_errors

logger = get_logger(__name__)


class TavilySearchService:
    """Web search service backed by Tavily. Same interface as SearchService."""

    def __init__(self):
        if not os.getenv("TAVILY_API_KEY"):
            raise ValueError("TAVILY_API_KEY not set")
        self.client = TavilySearch(max_results=5)

    @log_execution_time(logger, threshold_ms=100)
    @log_errors(logger)
    def search(self, query: str, num_results: int = 5) -> List[dict]:
        """
        Search using the Tavily Search API.

        Args:
            query: Search query string
            num_results: Number of results to fetch (default 5)

        Returns:
            List of dicts with keys: title, link, content
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        logger.debug(f"Starting Tavily web search | query={query[:50]}... | num_results={num_results}")

        self.client.max_results = num_results
        response = self.client.invoke({"query": query})
        results = response.get("results", []) if isinstance(response, dict) else []

        fetched = [
            {
                "title": item.get("title", ""),
                "link": item.get("url", ""),
                "content": item.get("content", ""),
            }
            for item in results
            if item.get("content")
        ]

        logger.info(f"Tavily web search completed | fetched={len(fetched)} results")
        return fetched
