from typing import List, Dict, Any, Optional, Annotated
from dataclasses import dataclass, field
import operator


@dataclass
class ResearchState:
    """Complete state management for research workflow"""

    # Input
    query: str = field(default="")
    depth: int = field(default=3)

    # Search & Sources
    search_queries: List[str] = field(default_factory=list)
    search_results: Annotated[List[Dict[str, Any]], operator.add] = field(default_factory=list)
    unique_sources: Annotated[List[str], operator.add] = field(default_factory=list)

    # Analysis
    content_analysis: List[Dict[str, Any]] = field(default_factory=list)
    knowledge_gaps: List[str] = field(default_factory=list)
    insights: List[str] = field(default_factory=list)

    # Synthesis
    research_summary: str = field(default="")
    final_report: str = field(default="")

    # Control Flow
    iteration: int = field(default=0)
    max_iterations: int = field(default=5)
    confidence_score: float = field(default=0.0)
    is_complete: bool = field(default=False)

    # Metadata
    total_sources: int = field(default=0)
    processing_time: float = field(default=0.0)
    error_message: str = field(default="")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ResearchState':
        """Create ResearchState from dictionary"""
        # Only include fields that exist in the dataclass
        valid_fields = {f.name for f in cls.__dataclass_fields__}
        filtered_data = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered_data)

    def to_dict(self) -> Dict[str, Any]:
        """Convert ResearchState to dictionary"""
        from dataclasses import asdict
        return asdict(self)
