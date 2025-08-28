from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime

class ResearchRequest(BaseModel):
    query: str = Field(..., description="Research query", min_length=5, max_length=500)
    depth: int = Field(default=3, description="Research depth", ge=1, le=5)
    max_sources: int = Field(default=20, description="Maximum sources to analyze", ge=5, le=100)

class SearchResult(BaseModel):
    title: str
    url: str
    content: str
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    published_date: Optional[str] = None

class ResearchProgress(BaseModel):
    stage: str
    progress_percentage: int = Field(ge=0, le=100)
    current_task: str
    sources_found: int
    insights_generated: int
    timestamp: datetime = Field(default_factory=datetime.now)

class ResearchResponse(BaseModel):
    query: str
    final_report: str
    confidence_score: float
    total_sources: int
    processing_time: float
    insights: List[str]
    sources: List[str]
