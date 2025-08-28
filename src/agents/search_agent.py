from src.models.ollama_client import ollama_client
from src.tools.tavily_search import tavily_search
from src.tools.vector_store import vector_store
from src.tools.memory_manager import memory_manager
from src.state import ResearchState
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)


class SearchAgent:
    """Agent responsible for information search and retrieval"""

    def __init__(self):
        self.name = "SearchAgent"
        logger.info("Initialized SearchAgent")

    def generate_search_queries(self, state: ResearchState) -> Dict[str, Any]:
        """Generate diverse search queries based on research topic and current gaps"""

        logger.info(f"Generating search queries for: {state.query}")

        # Consider existing gaps for query generation
        context = ""
        if state.knowledge_gaps:
            context = f"\nCurrent knowledge gaps to address:\n" + "\n".join(
                f"- {gap}" for gap in state.knowledge_gaps[-3:])

        # Generate queries using Ollama
        base_queries = ollama_client.generate_search_queries(
            research_query=state.query + context,
            num_queries=3
        )

        # Add refinement queries based on iteration
        if state.iteration > 0:
            refinement_context = f"Previous iteration findings, need more specific information about: {state.query}"
            refined_queries = ollama_client.generate_search_queries(
                research_query=refinement_context,
                num_queries=2
            )
            base_queries.extend(refined_queries)

        # Update state
        new_queries = [q for q in base_queries if q and len(q) > 3]

        return {
            "search_queries": new_queries
        }

    def execute_searches(self, state: ResearchState) -> Dict[str, Any]:
        """Execute search queries and gather results"""

        logger.info(f"Executing {len(state.search_queries)} search queries")

        # Get recent queries (last 3 to avoid overload)
        recent_queries = state.search_queries[-3:]

        all_results = []
        all_sources = []

        for query in recent_queries:
            try:
                # Check cache first
                cached_results = memory_manager.get_cached_search(query)

                if cached_results:
                    logger.info(f"Using cached results for: {query}")
                    results = cached_results
                else:
                    # Execute fresh search
                    search_results = tavily_search.search(
                        query=query,
                        max_results=6,
                        search_depth="advanced"
                    )

                    # Convert to dict format
                    results = [
                        {
                            "title": result.title,
                            "url": result.url,
                            "content": result.content,
                            "relevance_score": result.relevance_score,
                            "published_date": result.published_date,
                            "query_used": query
                        }
                        for result in search_results
                    ]

                    # Cache results
                    memory_manager.cache_search_results(query, results)

                all_results.extend(results)
                all_sources.extend([r["url"] for r in results if r["url"]])

                logger.info(f"Found {len(results)} results for query: {query}")

            except Exception as e:
                logger.error(f"Search failed for query '{query}': {e}")

        # Deduplicate sources
        unique_sources = list(dict.fromkeys(all_sources))  # Preserves order

        # Store in vector database for future similarity searches
        if all_results:
            try:
                session_id = f"research_{hash(state.query)}"
                vector_store.add_documents(all_results, session_id)
            except Exception as e:
                logger.error(f"Failed to store results in vector DB: {e}")

        return {
            "search_results": all_results,
            "unique_sources": unique_sources,
            "total_sources": len(unique_sources)
        }

    def enhance_with_similarity_search(self, state: ResearchState) -> Dict[str, Any]:
        """Enhance results with similarity search from vector store"""

        if not state.search_results:
            return {}

        try:
            session_id = f"research_{hash(state.query)}"

            # Search for related content
            similar_docs = vector_store.similarity_search(
                query=state.query,
                n_results=5,
                session_id=session_id
            )

            # Add high-similarity results to current batch
            enhanced_results = []
            for doc in similar_docs:
                if doc["similarity_score"] > 0.7:  # High similarity threshold
                    enhanced_results.append({
                        "title": doc["metadata"].get("title", "Archived Result"),
                        "url": doc["metadata"].get("url", ""),
                        "content": doc["content"],
                        "relevance_score": doc["similarity_score"],
                        "source_type": "similarity_match"
                    })

            if enhanced_results:
                logger.info(f"Added {len(enhanced_results)} similarity-enhanced results")
                return {"search_results": enhanced_results}

        except Exception as e:
            logger.error(f"Error in similarity search enhancement: {e}")

        return {}


# Global instance
search_agent = SearchAgent()
