"""Simple web search service using Brave Search API."""
import os
import re
import time
import logging
from pathlib import Path
from typing import List, Optional
from bs4 import BeautifulSoup
import requests
from app.utils.logger import get_logger, log_execution_time, log_errors

logger = get_logger(__name__)

METADATA_DIR = Path(__file__).parent.parent.parent / "metadata"


class SearchService:
    """Web search and content fetching service."""

    USER_AGENTS = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    ]

    def __init__(self):
        self.api_key = os.getenv("BRAVE_API_KEY")
        self.user_agent_index = 0
        self.api_call_count = 0

    @log_execution_time(logger, threshold_ms=100)
    @log_errors(logger)
    def search(self, query: str, num_results: int = 5) -> List[dict]:
        """
        Search using Brave Search API and fetch content from top results.

        Args:
            query: Search query string
            num_results: Number of results to fetch (default 5)

        Returns:
            List of dicts with keys: title, link, content
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if not self.api_key:
            raise ValueError("BRAVE_API_KEY not set")

        logger.debug(f"Starting web search | query={query[:50]}... | num_results={num_results}")

        self.api_call_count = 0

        # Search using Brave API
        search_results = self._brave_search(query, num_results)
        self.api_call_count += 1
        if not search_results:
            logger.warning(f"No search results found for query")
            return []

        # Fetch content from top results
        fetched = []
        for result in search_results:
            content = self._fetch_url_content(result.get("link"))
            self.api_call_count += 1  # Count each fetch as an API call
            if content:
                fetched.append({
                    "title": result.get("title"),
                    "link": result.get("link"),
                    "content": content
                })
                self._write_fetch_to_file(query, result.get("title"), result.get("link"), content)

        logger.info(f"Web search completed | fetched={len(fetched)} results | api_calls={self.api_call_count}")
        return fetched

    @log_execution_time(logger, threshold_ms=100)
    @log_errors(logger)
    def _brave_search(self, query: str, num_results: int = 5) -> List[dict]:
        """Call Brave Search API."""
        logger.debug("Calling Brave Search API...")
        url = "https://api.search.brave.com/res/v1/web/search"
        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": self.api_key,
        }
        params = {
            "q": query,
            "count": num_results,
        }

        try:
            logger.debug("Making request to Brave API...")
            response = requests.get(url, headers=headers, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()
            results = data.get("web", {}).get("results", [])
            logger.debug(f"Got {len(results)} raw results from API")

            parsed_results = []
            for item in results:
                if isinstance(item, dict):
                    parsed_results.append({
                        "title": item.get("title", ""),
                        "link": item.get("url", ""),
                    })

            logger.info(f"Brave API search completed | parsed_results={len(parsed_results)}")
            return parsed_results

        except Exception as e:
            logger.error(f"Brave Search API error: {e}")
            raise Exception(f"Brave Search API error: {e}")

    @log_execution_time(logger, threshold_ms=50)
    def _fetch_url_content(self, url: str) -> Optional[str]:
        """Fetch and extract text content from a URL."""
        try:
            logger.debug(f"Fetching content from: {url[:60]}...")
            headers = self._get_headers()
            response = requests.get(url, headers=headers, timeout=5)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, "html.parser")

            # Remove script and style elements
            for element in soup(["script", "style"]):
                element.decompose()

            # Get text
            text = soup.get_text(separator=" ", strip=True)
            text = " ".join(text.split())

            if text:
                logger.debug(f"Content extracted | characters={len(text)}")
                return text
            else:
                logger.debug("No content found in page")
                return None

        except Exception as e:
            logger.debug(f"Failed to fetch content | error={str(e)[:50]}")
            return None

    def _write_fetch_to_file(self, query: str, title: str, link: str, content: str) -> None:
        """Write a single fetch result to its own text file under metadate/."""
        try:
            METADATA_DIR.mkdir(parents=True, exist_ok=True)

            slug = re.sub(r"[^a-zA-Z0-9]+", "-", (title or link or "result")).strip("-")[:60] or "result"
            filename = f"{time.strftime('%Y%m%d-%H%M%S')}_{slug}.txt"
            file_path = METADATA_DIR / filename

            with open(file_path, "w", encoding="utf-8") as f:
                f.write(f"Query: {query}\n")
                f.write(f"Title: {title}\n")
                f.write(f"URL: {link}\n")
                f.write(f"Fetched: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"{'-'*80}\n")
                f.write(content)

            logger.debug(f"Fetch result written to file | path={file_path}")
        except Exception as e:
            logger.debug(f"Failed to write fetch result to file | error={str(e)[:80]}")

    def _get_headers(self) -> dict:
        """Get headers with rotating User-Agent."""
        user_agent = self.USER_AGENTS[self.user_agent_index % len(self.USER_AGENTS)]
        self.user_agent_index += 1

        return {
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        }
