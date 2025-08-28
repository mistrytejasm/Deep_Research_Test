from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from src.api.routes import router
from src.api.middleware import (
    RequestLoggingMiddleware,
    RateLimitMiddleware,
    CacheMiddleware,
    ErrorHandlingMiddleware
)
from src.config import config
from src.tools.cache_manager import cache_manager
import logging
import uvicorn

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL.upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting Deep Research Agent API")
    logger.info(f"Ollama Model: {config.OLLAMA_MODEL}")
    logger.info(f"Tavily API: {'Configured' if config.TAVILY_API_KEY else 'Missing'}")

    # Log cache backend
    cache_stats = cache_manager.get_cache_stats()
    logger.info(f"Cache backend: {cache_stats['backend']}")

    yield

    # Shutdown
    logger.info("Shutting down Deep Research Agent API")

    # Clear expired cache entries
    if not cache_manager.use_redis:
        cleared = cache_manager.clear_expired()
        logger.info(f"Cleared {cleared} expired cache entries during shutdown")


# Initialize FastAPI app with lifespan
app = FastAPI(
    title="Deep Research Agent API",
    description="AI-powered research agent using Ollama + Llama 3.2 3B and Tavily search",
    version="1.0.0",
    lifespan=lifespan  # ✅ New way instead of on_event
)

# Add middleware in order of execution
app.add_middleware(ErrorHandlingMiddleware)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(RateLimitMiddleware, calls_per_minute=30)
# Temporarily disable cache middleware to fix the error
# app.add_middleware(CacheMiddleware, cache_ttl=3600)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api/v1")


# Health check with cache stats
@app.get("/health/detailed")
async def detailed_health_check():
    """Detailed health check including cache status"""
    cache_stats = cache_manager.get_cache_stats()

    return {
        "status": "healthy",
        "service": "deep-research-agent",
        "model": config.OLLAMA_MODEL,
        "cache": cache_stats,
        "database": "chromadb"
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level=config.LOG_LEVEL.lower()
    )
