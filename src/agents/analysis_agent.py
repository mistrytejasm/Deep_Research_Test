from src.models.ollama_client import ollama_client
from src.state import ResearchState
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)


class AnalysisAgent:
    """Agent responsible for analyzing content and identifying gaps"""

    def __init__(self):
        self.name = "AnalysisAgent"
        logger.info("Initialized AnalysisAgent")

    def analyze_search_results(self, state: ResearchState) -> Dict[str, Any]:
        """Analyze recent search results and extract insights"""

        if not state.search_results:
            logger.warning("No search results to analyze")
            return {"content_analysis": [], "confidence_score": 0.0}

        logger.info(f"Analyzing {len(state.search_results)} search results")

        # Get recent batch of results (last 10 for analysis)
        recent_results = state.search_results[-10:]

        # Perform analysis using Ollama
        analysis = ollama_client.analyze_content_quality(
            content_batch=recent_results,
            research_query=state.query
        )

        # Update accumulated insights
        new_insights = analysis.get("insights", [])
        all_insights = list(state.insights) + new_insights

        # Remove duplicate insights (simple deduplication)
        unique_insights = []
        seen = set()
        for insight in all_insights:
            insight_key = insight.lower().strip()
            if insight_key not in seen and len(insight_key) > 10:
                unique_insights.append(insight)
                seen.add(insight_key)

        # Assess overall progress
        progress_score = self._calculate_progress_score(state, analysis)

        logger.info(f"Analysis complete - Confidence: {analysis.get('confidence_score', 0.5):.2f}, "
                    f"New insights: {len(new_insights)}")

        return {
            "content_analysis": [analysis],
            "insights": unique_insights,
            "knowledge_gaps": analysis.get("gaps", []),
            "confidence_score": progress_score
        }

    def evaluate_research_completeness(self, state: ResearchState) -> Dict[str, Any]:
        """Evaluate if research is complete or needs more iteration"""

        logger.info("Evaluating research completeness")

        # Completeness criteria
        has_sufficient_sources = state.total_sources >= 8
        has_high_confidence = state.confidence_score >= 0.75
        has_insights = len(state.insights) >= 3
        reached_max_iterations = state.iteration >= state.max_iterations

        # Calculate overall completeness
        completeness_score = sum([
            has_sufficient_sources * 0.3,
            has_high_confidence * 0.4,
            has_insights * 0.3
        ])

        is_complete = (
                completeness_score >= 0.7 or
                reached_max_iterations or
                len(state.knowledge_gaps) == 0
        )

        logger.info(f"Completeness evaluation - Score: {completeness_score:.2f}, "
                    f"Complete: {is_complete}, Sources: {state.total_sources}, "
                    f"Confidence: {state.confidence_score:.2f}")

        return {
            "is_complete": is_complete,
            "confidence_score": max(state.confidence_score, completeness_score)
        }

    def _calculate_progress_score(self, state: ResearchState, current_analysis: Dict[str, Any]) -> float:
        """Calculate overall progress score"""

        # Base confidence from current analysis
        base_confidence = current_analysis.get("confidence_score", 0.5)

        # Bonus for iteration progress
        iteration_bonus = min(state.iteration * 0.1, 0.3)

        # Bonus for source diversity
        source_bonus = min(len(state.unique_sources) * 0.02, 0.2)

        # Bonus for accumulated insights
        insight_bonus = min(len(state.insights) * 0.05, 0.3)

        # Penalty for knowledge gaps
        gap_penalty = min(len(state.knowledge_gaps) * 0.05, 0.2)

        total_score = base_confidence + iteration_bonus + source_bonus + insight_bonus - gap_penalty

        return max(0.0, min(1.0, total_score))


# Global instance
analysis_agent = AnalysisAgent()
