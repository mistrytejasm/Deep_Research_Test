from langgraph.graph import StateGraph, START, END
from src.state import ResearchState
from src.agents.search_agent import search_agent
from src.agents.analysis_agent import analysis_agent
from src.agents.synthesis_agent import synthesis_agent
from typing import Dict, Any, Literal
import logging
import time

logger = logging.getLogger(__name__)


class ResearchOrchestrator:
    """Main orchestrator agent using LangGraph"""

    def __init__(self):
        self.graph = self._build_graph()
        logger.info("Initialized ResearchOrchestrator with LangGraph")

    def _build_graph(self) -> StateGraph:
        """Build the complete research workflow graph"""

        workflow = StateGraph(ResearchState)

        # Add agent nodes
        workflow.add_node("generate_queries", search_agent.generate_search_queries)
        workflow.add_node("execute_search", search_agent.execute_searches)
        workflow.add_node("enhance_search", search_agent.enhance_with_similarity_search)
        workflow.add_node("analyze_results", analysis_agent.analyze_search_results)
        workflow.add_node("evaluate_completeness", analysis_agent.evaluate_research_completeness)
        workflow.add_node("create_summary", synthesis_agent.create_research_summary)
        workflow.add_node("generate_report", synthesis_agent.generate_final_report)

        # Define workflow edges
        workflow.add_edge(START, "generate_queries")
        workflow.add_edge("generate_queries", "execute_search")
        workflow.add_edge("execute_search", "enhance_search")
        workflow.add_edge("enhance_search", "analyze_results")
        workflow.add_edge("analyze_results", "evaluate_completeness")

        # Conditional edge: continue or finish
        workflow.add_conditional_edges(
            "evaluate_completeness",
            self._should_continue_research,
            {
                "continue": "generate_queries",
                "summarize": "create_summary"
            }
        )

        workflow.add_edge("create_summary", "generate_report")
        workflow.add_edge("generate_report", END)

        return workflow.compile()

    def _should_continue_research(self, state: ResearchState) -> Literal["continue", "summarize"]:
        """Decision function for continuing research or moving to synthesis"""

        # Update iteration counter
        state.iteration += 1

        logger.info(f"Iteration {state.iteration}: Confidence={state.confidence_score:.2f}, "
                    f"Sources={state.total_sources}, Complete={state.is_complete}")

        # Decision logic
        if state.is_complete:
            return "summarize"

        if state.iteration >= state.max_iterations:
            logger.info("Reached maximum iterations, proceeding to synthesis")
            return "summarize"

        if state.confidence_score >= 0.85 and state.total_sources >= 10:
            logger.info("High confidence achieved, proceeding to synthesis")
            return "summarize"

        if len(state.knowledge_gaps) == 0 and len(state.insights) >= 5:
            logger.info("No knowledge gaps remaining, proceeding to synthesis")
            return "summarize"

        logger.info("Continuing research for another iteration")
        return "continue"

    async def research(self, query: str, depth: int = 3, max_iterations: int = 5) -> ResearchState:
        """Execute complete research workflow"""

        start_time = time.time()

        logger.info(f"Starting research for: '{query}' (depth={depth}, max_iter={max_iterations})")

        # Initialize state
        initial_state = ResearchState(
            query=query,
            depth=depth,
            max_iterations=max_iterations,
            iteration=0
        )

        try:
            # Execute the graph - THIS IS WHERE THE ISSUE OCCURS
            result = await self.graph.ainvoke(initial_state)

            # Convert result back to ResearchState if it's a dict
            if isinstance(result, dict):
                logger.warning("Graph returned dict, converting to ResearchState")
                final_state = ResearchState(**result)
            else:
                final_state = result

            # Calculate processing time
            processing_time = time.time() - start_time
            final_state.processing_time = processing_time

            logger.info(f"Research completed in {processing_time:.2f}s - "
                        f"Confidence: {final_state.confidence_score:.2f}, "
                        f"Sources: {final_state.total_sources}")

            return final_state

        except Exception as e:
            logger.error(f"Research workflow failed: {e}")

            # Return error state
            error_state = ResearchState(
                query=query,
                error_message=str(e),
                processing_time=time.time() - start_time
            )
            return error_state

    def research_sync(self, query: str, depth: int = 3, max_iterations: int = 5) -> ResearchState:
        """Synchronous version of research workflow"""

        start_time = time.time()

        logger.info(f"Starting synchronous research for: '{query}'")

        # Initialize state
        state = ResearchState(
            query=query,
            depth=depth,
            max_iterations=max_iterations,
            iteration=0
        )

        try:
            # Execute the graph synchronously
            result = self.graph.invoke(state)

            # ✅ FIX: Convert result back to ResearchState if it's a dict
            if isinstance(result, dict):
                logger.warning("Graph returned dict, converting to ResearchState")
                final_state = ResearchState(**result)
            else:
                final_state = result

            # Calculate processing time
            processing_time = time.time() - start_time
            final_state.processing_time = processing_time

            logger.info(f"Synchronous research completed in {processing_time:.2f}s")

            return final_state

        except Exception as e:
            logger.error(f"Synchronous research workflow failed: {e}")

            # Return error state
            error_state = ResearchState(
                query=query,
                error_message=str(e),
                processing_time=time.time() - start_time
            )
            return error_state


# Global instance
orchestrator = ResearchOrchestrator()
