from fastapi import APIRouter, HTTPException, BackgroundTasks
from src.models.schemas import ResearchRequest, ResearchResponse, ResearchProgress
from src.agents.orchestrator import orchestrator
from src.tools.memory_manager import memory_manager
import uuid
import logging

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/research", response_model=ResearchResponse)
async def research_endpoint(request: ResearchRequest):
    """Main research endpoint"""
    try:
        logger.info(f"Research request: {request.query}")

        # Execute research
        result = orchestrator.research_sync(
            query=request.query,
            depth=request.depth,
            max_iterations=request.depth + 2
        )

        # Check for errors
        if result.error_message:
            logger.error(f"Research failed: {result.error_message}")
            raise HTTPException(status_code=500, detail=result.error_message)

        # ✅ FIX: Ensure we have all required fields with defaults
        response = ResearchResponse(
            query=result.query or request.query,
            final_report=result.final_report or "No report generated",
            confidence_score=result.confidence_score,
            total_sources=result.total_sources,
            processing_time=result.processing_time,
            insights=result.insights if result.insights else [],
            sources=result.unique_sources[:20] if result.unique_sources else []
        )

        logger.info(f"Research completed successfully for: {request.query}")
        return response

    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Research endpoint error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get("/research/status/{session_id}")
async def get_research_status(session_id: str):
    """Get research status for async operations"""
    try:
        session_data = memory_manager.load_session(session_id)

        if not session_data:
            raise HTTPException(status_code=404, detail="Session not found")

        return session_data

    except Exception as e:
        logger.error(f"Status endpoint error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "deep-research-agent",
        "model": "llama3.2:3b-instruct-q4_K_M"
    }


@router.post("/research/async")
async def research_async_endpoint(request: ResearchRequest, background_tasks: BackgroundTasks):
    """Async research endpoint for long-running requests"""

    session_id = str(uuid.uuid4())

    # Store initial session
    memory_manager.store_session(session_id, {
        "status": "initiated",
        "query": request.query,
        "progress": 0
    })

    # Add background task
    background_tasks.add_task(
        execute_async_research,
        session_id,
        request.query,
        request.depth
    )

    return {"session_id": session_id, "status": "initiated"}


async def execute_async_research(session_id: str, query: str, depth: int):
    """Background task for async research"""
    try:
        # Update status
        memory_manager.store_session(session_id, {
            "status": "in_progress",
            "query": query,
            "progress": 25
        })

        # Execute research
        result = orchestrator.research_sync(query, depth)

        # Store final result
        memory_manager.store_session(session_id, {
            "status": "completed",
            "query": query,
            "progress": 100,
            "result": {
                "final_report": result.final_report,
                "confidence_score": result.confidence_score,
                "total_sources": result.total_sources,
                "processing_time": result.processing_time,
                "insights": result.insights
            }
        })

    except Exception as e:
        logger.error(f"Async research failed for session {session_id}: {e}")

        memory_manager.store_session(session_id, {
            "status": "failed",
            "query": query,
            "progress": 0,
            "error": str(e)
        })
