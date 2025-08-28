from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from typing import List, Dict, Any
from src.config import config
import logging

logger = logging.getLogger(__name__)


class OllamaClient:
    """Ollama LLM client for local inference"""

    def __init__(self):
        self.llm = ChatOllama(
            base_url=config.OLLAMA_BASE_URL,
            model=config.OLLAMA_MODEL,
            temperature=0.1,
            num_predict=10000,  # Max output tokens
            repeat_penalty=1.1,
            top_k=40,
            top_p=0.9,
        )
        logger.info(f"Initialized Ollama client with model: {config.OLLAMA_MODEL}")

    def generate_response(self, system_prompt: str, user_prompt: str) -> str:
        """Generate response using Ollama"""
        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ]

            response = self.llm.invoke(messages)
            return response.content.strip()

        except Exception as e:
            logger.error(f"Ollama generation error: {e}")
            return f"Error generating response: {str(e)}"

    def generate_search_queries(self, research_query: str, num_queries: int = 3) -> List[str]:
        """Generate targeted search queries"""
        system_prompt = """You are a research query specialist. Generate diverse, specific search queries for comprehensive research.

Rules:
- Create varied queries targeting different aspects
- Use specific keywords and technical terms
- Include current/recent qualifiers when relevant
- Each query should be 3-8 words
- Return only the queries, one per line"""

        user_prompt = f"""Research Topic: {research_query}

Generate {num_queries} diverse search queries:"""

        response = self.generate_response(system_prompt, user_prompt)
        queries = [q.strip() for q in response.split('\n') if q.strip() and not q.strip().isdigit()]
        return queries[:num_queries]

    def analyze_content_quality(self, content_batch: List[Dict[str, Any]], research_query: str) -> Dict[str, Any]:
        """Analyze content quality and extract insights"""

        # Prepare content summary for analysis
        content_summary = "\n\n".join([
            f"Source: {item.get('title', 'Unknown')}\nContent: {item.get('content', '')[:500]}..."
            for item in content_batch[:5]  # Analyze top 5 sources
        ])

        system_prompt = """You are a research analyst. Analyze content and provide structured insights.

Return your analysis in this exact format:
INSIGHTS:
- [Key insight 1]
- [Key insight 2]
- [Key insight 3]

GAPS:
- [Knowledge gap 1]
- [Knowledge gap 2]

CONFIDENCE: [0.0-1.0 score]

QUALITY: [high/medium/low]"""

        user_prompt = f"""Research Query: {research_query}

Content to Analyze:
{content_summary}

Provide structured analysis:"""

        response = self.generate_response(system_prompt, user_prompt)

        # Parse structured response
        analysis = self._parse_analysis_response(response)
        return analysis

    def synthesize_report(self, query: str, insights: List[str], sources: List[str]) -> str:
        """Generate comprehensive research report"""

        insights_text = "\n".join([f"• {insight}" for insight in insights])

        system_prompt = """You are an expert research writer. Create comprehensive, well-structured research reports.

Structure your report as:
# Research Report: [Title]

## Executive Summary
[2-3 sentence overview]

## Key Findings
[Detailed findings with explanations]

## Analysis & Insights
[Deep analysis of the findings]

## Conclusions
[Main conclusions and implications]

## Sources Analyzed
[Number of sources and brief quality assessment]

Use professional language, clear headings, and logical flow."""

        user_prompt = f"""Research Query: {query}

Key Insights Found:
{insights_text}

Total Sources Analyzed: {len(sources)}

Generate a comprehensive research report:"""

        report = self.generate_response(system_prompt, user_prompt)
        return report

    def _parse_analysis_response(self, response: str) -> Dict[str, Any]:
        """Parse structured analysis response"""
        analysis = {
            "insights": [],
            "gaps": [],
            "confidence_score": 0.5,
            "quality": "medium"
        }

        try:
            lines = response.split('\n')
            current_section = None

            for line in lines:
                line = line.strip()
                if line.startswith('INSIGHTS:'):
                    current_section = 'insights'
                elif line.startswith('GAPS:'):
                    current_section = 'gaps'
                elif line.startswith('CONFIDENCE:'):
                    try:
                        conf_str = line.split(':', 1)[1].strip()
                        analysis["confidence_score"] = float(conf_str)
                    except:
                        pass
                elif line.startswith('QUALITY:'):
                    analysis["quality"] = line.split(':', 1)[1].strip().lower()
                elif line.startswith('- ') and current_section:
                    analysis[current_section].append(line[2:])

        except Exception as e:
            logger.error(f"Error parsing analysis response: {e}")

        return analysis


# Global instance
ollama_client = OllamaClient()
