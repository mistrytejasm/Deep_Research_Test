import json
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
import hashlib
import os
import logging

logger = logging.getLogger(__name__)


class MemoryManager:
    """Simple file-based session memory management"""

    def __init__(self, cache_dir: str = "./data/cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        logger.info(f"Initialized memory manager with cache dir: {cache_dir}")

    def get_session_file(self, session_id: str) -> str:
        """Get session file path"""
        return os.path.join(self.cache_dir, f"session_{session_id}.json")

    def store_session(self, session_id: str, data: Dict[str, Any], ttl_hours: int = 24) -> None:
        """Store session data with TTL"""
        try:
            session_data = {
                "data": data,
                "timestamp": datetime.now().isoformat(),
                "expires_at": (datetime.now() + timedelta(hours=ttl_hours)).isoformat(),
                "session_id": session_id
            }

            session_file = self.get_session_file(session_id)
            with open(session_file, 'w') as f:
                json.dump(session_data, f, indent=2, default=str)

            logger.info(f"Stored session data for: {session_id}")

        except Exception as e:
            logger.error(f"Error storing session {session_id}: {e}")

    def load_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Load session data if not expired"""
        try:
            session_file = self.get_session_file(session_id)

            if not os.path.exists(session_file):
                return None

            with open(session_file, 'r') as f:
                session_data = json.load(f)

            # Check if expired
            expires_at = datetime.fromisoformat(session_data.get("expires_at", ""))
            if datetime.now() > expires_at:
                os.remove(session_file)  # Clean up expired session
                return None

            logger.info(f"Loaded session data for: {session_id}")
            return session_data.get("data", {})

        except Exception as e:
            logger.error(f"Error loading session {session_id}: {e}")
            return None

    def cache_search_results(self, query: str, results: List[Dict[str, Any]], ttl_hours: int = 6) -> None:
        """Cache search results"""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        cache_key = f"search_{query_hash}"
        self.store_session(cache_key, {"query": query, "results": results}, ttl_hours)

    def get_cached_search(self, query: str) -> Optional[List[Dict[str, Any]]]:
        """Get cached search results"""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        cache_key = f"search_{query_hash}"
        cached_data = self.load_session(cache_key)

        if cached_data and cached_data.get("query") == query:
            return cached_data.get("results", [])
        return None

    def cleanup_expired_sessions(self) -> None:
        """Clean up expired session files"""
        try:
            now = datetime.now()
            cleaned = 0

            for filename in os.listdir(self.cache_dir):
                if filename.startswith("session_") and filename.endswith(".json"):
                    filepath = os.path.join(self.cache_dir, filename)

                    try:
                        with open(filepath, 'r') as f:
                            session_data = json.load(f)

                        expires_at = datetime.fromisoformat(session_data.get("expires_at", ""))
                        if now > expires_at:
                            os.remove(filepath)
                            cleaned += 1

                    except Exception as e:
                        logger.warning(f"Error checking session file {filename}: {e}")

            if cleaned > 0:
                logger.info(f"Cleaned up {cleaned} expired session files")

        except Exception as e:
            logger.error(f"Error during cleanup: {e}")


# Global instance
memory_manager = MemoryManager()
