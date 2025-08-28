from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.base import RequestResponseEndpoint
import time
import logging
import json
import uuid
from typing import Dict, Any
from src.tools.memory_manager import memory_manager

logger = logging.getLogger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware for logging requests and responses"""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        # Generate request ID
        request_id = str(uuid.uuid4())[:8]

        # Log request
        start_time = time.time()
        logger.info(f"[{request_id}] {request.method} {request.url.path} - Started")

        # Add request ID to request state
        request.state.request_id = request_id

        try:
            # Process request
            response = await call_next(request)

            # Calculate processing time
            process_time = time.time() - start_time

            # Log response
            logger.info(f"[{request_id}] {request.method} {request.url.path} - "
                        f"Status: {response.status_code}, Time: {process_time:.3f}s")

            # Add headers
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Process-Time"] = str(process_time)

            return response

        except Exception as e:
            process_time = time.time() - start_time
            logger.error(f"[{request_id}] {request.method} {request.url.path} - "
                         f"Error: {str(e)}, Time: {process_time:.3f}s")
            raise


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple rate limiting middleware"""

    def __init__(self, app, calls_per_minute: int = 60):
        super().__init__(app)
        self.calls_per_minute = calls_per_minute
        self.requests: Dict[str, list] = {}

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        # Get client IP
        client_ip = request.client.host if request.client else "unknown"

        # Clean old requests
        current_time = time.time()
        if client_ip in self.requests:
            # Remove requests older than 1 minute
            self.requests[client_ip] = [
                req_time for req_time in self.requests[client_ip]
                if current_time - req_time < 60
            ]
        else:
            self.requests[client_ip] = []

        # Check rate limit
        if len(self.requests[client_ip]) >= self.calls_per_minute:
            logger.warning(f"Rate limit exceeded for IP: {client_ip}")
            return Response(
                content=json.dumps({"error": "Rate limit exceeded. Try again later."}),
                status_code=429,
                media_type="application/json"
            )

        # Add current request
        self.requests[client_ip].append(current_time)

        # Process request
        response = await call_next(request)
        return response


# src/api/middleware.py (Updated CacheMiddleware class only)
class CacheMiddleware(BaseHTTPMiddleware):
    """Caching middleware for research requests"""

    def __init__(self, app, cache_ttl: int = 3600):
        super().__init__(app)
        self.cache_ttl = cache_ttl

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        # Only cache specific endpoints
        should_cache = (
                request.method == "GET" or
                (request.method == "POST" and "/research" in str(request.url.path))
        )

        if should_cache:
            cache_key = await self._generate_cache_key(request)

            # Try to get cached response
            cached_response = memory_manager.load_session(f"cache_{cache_key}")

            if cached_response:
                logger.info(f"Cache hit for key: {cache_key}")
                return Response(
                    content=json.dumps(cached_response["data"]),
                    status_code=cached_response["status_code"],
                    media_type="application/json",
                    headers={"X-Cache": "HIT"}
                )

        # Process request
        response = await call_next(request)

        # Cache successful JSON responses only
        if (should_cache and
                response.status_code == 200 and
                response.headers.get("content-type", "").startswith("application/json")):

            try:
                cache_key = await self._generate_cache_key(request)
                response_body = b""

                # Read response body
                async for chunk in response.body_iterator:
                    response_body += chunk

                # Parse JSON response
                response_data = json.loads(response_body.decode())

                # Store in cache
                memory_manager.store_session(
                    f"cache_{cache_key}",
                    {
                        "data": response_data,
                        "status_code": response.status_code
                    },
                    ttl_hours=self.cache_ttl // 3600
                )

                # Return response with cache miss header
                return Response(
                    content=response_body,
                    status_code=response.status_code,
                    media_type="application/json",
                    headers={"X-Cache": "MISS"}
                )

            except Exception as e:
                logger.error(f"Error caching response: {e}")

        return response

    async def _generate_cache_key(self, request: Request) -> str:
        """Generate cache key from request"""
        import hashlib

        # Include method, path, and query params
        key_data = f"{request.method}:{request.url.path}:{request.url.query}"

        # For POST requests, include body
        if request.method == "POST":
            try:
                # Clone request to read body without consuming it
                body = await request.body()
                if body:
                    key_data += f":{body.decode()}"
            except:
                pass

        # Generate hash
        return hashlib.md5(key_data.encode()).hexdigest()


class ErrorHandlingMiddleware(BaseHTTPMiddleware):
    """Global error handling middleware"""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        try:
            response = await call_next(request)
            return response

        except Exception as e:
            request_id = getattr(request.state, 'request_id', 'unknown')
            logger.error(f"[{request_id}] Unhandled error: {str(e)}", exc_info=True)

            return Response(
                content=json.dumps({
                    "error": "Internal server error",
                    "message": str(e),
                    "request_id": request_id
                }),
                status_code=500,
                media_type="application/json"
            )
