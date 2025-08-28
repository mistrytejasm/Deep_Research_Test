from tavily import TavilyClient
from src.config import config
from src.models.schemas import SearchResult
from typing import List, Dict, Any
import logging
import hashlib
import time

logger = logging.getLogger(__name__)


class TavilySearchTool:
    """Tavily search integration for research agent"""

    def __init__(self):
        self.client = TavilyClient(api_key=config.TAVILY_API_KEY)
        self.search_cache = {}  # Simple in-memory cache
        logger.info("Initialized Tavily search client")

    def search(self, query: str, max_results: int = 10, search_depth: str = "advanced") -> List[SearchResult]:
        """Execute search with caching"""

        # Check cache first
        cache_key = hashlib.md5(f"{query}_{max_results}_{search_depth}".encode()).hexdigest()
        if cache_key in self.search_cache:
            logger.info(f"Using cached results for: {query}")
            return self.search_cache[cache_key]

        try:
            logger.info(f"Executing Tavily search: {query}")

            response = self.client.search(
                query=query,
                search_depth=search_depth,  # "basic" or "advanced"
                max_results=max_results,
                include_answer=True,
                include_raw_content=True,
                include_images=False
            )

            # Process results
            search_results = []
            for result in response.get('results', []):
                search_result = SearchResult(
                    title=result.get('title', 'No Title'),
                    url=result.get('url', ''),
                    content=result.get('content', ''),
                    relevance_score=result.get('score', 0.5),
                    published_date=result.get('published_date', None)
                )
                search_results.append(search_result)

            # Cache results
            self.search_cache[cache_key] = search_results

            logger.info(f"Found {len(search_results)} results for: {query}")
            return search_results

        except Exception as e:
            logger.error(f"Tavily search error for query '{query}': {e}")
            return []

    def multi_query_search(self, queries: List[str], max_results_per_query: int = 5) -> List[SearchResult]:
        """Execute multiple searches and combine results"""

        all_results = []
        seen_urls = set()

        for query in queries:
            results = self.search(query, max_results=max_results_per_query)

            # Deduplicate by URL
            for result in results:
                if result.url not in seen_urls:
                    seen_urls.add(result.url)
                    all_results.append(result)

        # Sort by relevance score
        all_results.sort(key=lambda x: x.relevance_score, reverse=True)

        logger.info(f"Combined search found {len(all_results)} unique results")
        return all_results


# Global instance
tavily_search = TavilySearchTool()
