import redis
import json
import hashlib
import pickle
from typing import Dict, Any, Optional, List, Union
from datetime import datetime, timedelta
import os
import logging
from src.config import config

logger = logging.getLogger(__name__)


class CacheManager:
    """Enhanced cache manager supporting both Redis and file-based caching"""

    def __init__(self, use_redis: bool = True):
        self.use_redis = use_redis and self._test_redis_connection()

        if self.use_redis:
            self._init_redis()
            logger.info("Cache manager initialized with Redis backend")
        else:
            self._init_file_cache()
            logger.info("Cache manager initialized with file-based backend")

    def _test_redis_connection(self) -> bool:
        """Test if Redis is available"""
        try:
            redis_client = redis.from_url(config.REDIS_URL, decode_responses=True)
            redis_client.ping()
            return True
        except Exception as e:
            logger.warning(f"Redis not available, falling back to file cache: {e}")
            return False

    def _init_redis(self):
        """Initialize Redis connection"""
        try:
            self.redis_client = redis.from_url(
                config.REDIS_URL,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
                retry_on_timeout=True
            )
            # Test connection
            self.redis_client.ping()

        except Exception as e:
            logger.error(f"Failed to initialize Redis: {e}")
            self.use_redis = False
            self._init_file_cache()

    def _init_file_cache(self):
        """Initialize file-based cache"""
        self.cache_dir = os.path.join(config.CHROMA_DB_PATH, "..", "cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.redis_client = None

    def set(self, key: str, value: Any, ttl: int = 3600) -> bool:
        """Set cache value with TTL (Time To Live)"""
        try:
            if self.use_redis:
                return self._redis_set(key, value, ttl)
            else:
                return self._file_set(key, value, ttl)
        except Exception as e:
            logger.error(f"Cache set error for key '{key}': {e}")
            return False

    def get(self, key: str) -> Optional[Any]:
        """Get cache value"""
        try:
            if self.use_redis:
                return self._redis_get(key)
            else:
                return self._file_get(key)
        except Exception as e:
            logger.error(f"Cache get error for key '{key}': {e}")
            return None

    def delete(self, key: str) -> bool:
        """Delete cache value"""
        try:
            if self.use_redis:
                return self._redis_delete(key)
            else:
                return self._file_delete(key)
        except Exception as e:
            logger.error(f"Cache delete error for key '{key}': {e}")
            return False

    def exists(self, key: str) -> bool:
        """Check if key exists in cache"""
        try:
            if self.use_redis:
                return bool(self.redis_client.exists(key))
            else:
                return self._file_exists(key)
        except Exception as e:
            logger.error(f"Cache exists check error for key '{key}': {e}")
            return False

    def clear_expired(self) -> int:
        """Clear expired cache entries (file-based only)"""
        if self.use_redis:
            # Redis handles expiration automatically
            return 0

        return self._file_clear_expired()

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        try:
            if self.use_redis:
                info = self.redis_client.info()
                return {
                    "backend": "redis",
                    "total_keys": info.get("db0", {}).get("keys", 0),
                    "memory_used": info.get("used_memory_human", "unknown"),
                    "connected": True
                }
            else:
                file_count = len([f for f in os.listdir(self.cache_dir) if f.endswith('.cache')])
                return {
                    "backend": "file",
                    "total_files": file_count,
                    "cache_directory": self.cache_dir,
                    "connected": True
                }
        except Exception as e:
            return {
                "backend": "redis" if self.use_redis else "file",
                "connected": False,
                "error": str(e)
            }

    # Redis-specific methods
    def _redis_set(self, key: str, value: Any, ttl: int) -> bool:
        """Set value in Redis"""
        serialized_value = json.dumps(value, default=str)
        return bool(self.redis_client.setex(key, ttl, serialized_value))

    def _redis_get(self, key: str) -> Optional[Any]:
        """Get value from Redis"""
        value = self.redis_client.get(key)
        if value:
            return json.loads(value)
        return None

    def _redis_delete(self, key: str) -> bool:
        """Delete value from Redis"""
        return bool(self.redis_client.delete(key))

    # File-based methods
    def _get_file_path(self, key: str) -> str:
        """Get file path for cache key"""
        key_hash = hashlib.md5(key.encode()).hexdigest()
        return os.path.join(self.cache_dir, f"{key_hash}.cache")

    def _file_set(self, key: str, value: Any, ttl: int) -> bool:
        """Set value in file cache"""
        file_path = self._get_file_path(key)
        expires_at = datetime.now() + timedelta(seconds=ttl)

        cache_data = {
            "value": value,
            "expires_at": expires_at.isoformat(),
            "created_at": datetime.now().isoformat(),
            "key": key
        }

        with open(file_path, 'w') as f:
            json.dump(cache_data, f, default=str)

        return True

    def _file_get(self, key: str) -> Optional[Any]:
        """Get value from file cache"""
        file_path = self._get_file_path(key)

        if not os.path.exists(file_path):
            return None

        try:
            with open(file_path, 'r') as f:
                cache_data = json.load(f)

            # Check expiration
            expires_at = datetime.fromisoformat(cache_data["expires_at"])
            if datetime.now() > expires_at:
                # Remove expired file
                os.remove(file_path)
                return None

            return cache_data["value"]

        except Exception as e:
            logger.warning(f"Error reading cache file {file_path}: {e}")
            # Remove corrupted file
            try:
                os.remove(file_path)
            except:
                pass
            return None

    def _file_delete(self, key: str) -> bool:
        """Delete value from file cache"""
        file_path = self._get_file_path(key)
        if os.path.exists(file_path):
            os.remove(file_path)
            return True
        return False

    def _file_exists(self, key: str) -> bool:
        """Check if file cache key exists and is not expired"""
        return self._file_get(key) is not None

    def _file_clear_expired(self) -> int:
        """Clear expired file cache entries"""
        cleared_count = 0

        try:
            for filename in os.listdir(self.cache_dir):
                if filename.endswith('.cache'):
                    file_path = os.path.join(self.cache_dir, filename)

                    try:
                        with open(file_path, 'r') as f:
                            cache_data = json.load(f)

                        expires_at = datetime.fromisoformat(cache_data["expires_at"])
                        if datetime.now() > expires_at:
                            os.remove(file_path)
                            cleared_count += 1

                    except Exception as e:
                        logger.warning(f"Error checking cache file {filename}: {e}")
                        # Remove corrupted file
                        os.remove(file_path)
                        cleared_count += 1

            if cleared_count > 0:
                logger.info(f"Cleared {cleared_count} expired cache entries")

        except Exception as e:
            logger.error(f"Error during cache cleanup: {e}")

        return cleared_count


# Specialized cache classes for different data types
class SearchResultCache:
    """Specialized cache for search results"""

    def __init__(self, cache_manager: CacheManager):
        self.cache = cache_manager
        self.prefix = "search_results:"
        self.default_ttl = 3600  # 1 hour

    def cache_search(self, query: str, results: List[Dict[str, Any]], ttl: Optional[int] = None) -> bool:
        """Cache search results for a query"""
        cache_key = self._generate_search_key(query)
        ttl = ttl or self.default_ttl

        cache_data = {
            "query": query,
            "results": results,
            "cached_at": datetime.now().isoformat(),
            "result_count": len(results)
        }

        return self.cache.set(cache_key, cache_data, ttl)

    def get_cached_search(self, query: str) -> Optional[List[Dict[str, Any]]]:
        """Get cached search results for a query"""
        cache_key = self._generate_search_key(query)
        cached_data = self.cache.get(cache_key)

        if cached_data and cached_data.get("query") == query:
            logger.info(f"Cache hit for search query: '{query}' ({cached_data.get('result_count', 0)} results)")
            return cached_data.get("results", [])

        return None

    def _generate_search_key(self, query: str) -> str:
        """Generate cache key for search query"""
        query_hash = hashlib.md5(query.lower().strip().encode()).hexdigest()
        return f"{self.prefix}{query_hash}"


class SessionCache:
    """Specialized cache for session data"""

    def __init__(self, cache_manager: CacheManager):
        self.cache = cache_manager
        self.prefix = "session:"
        self.default_ttl = 7200  # 2 hours

    def store_session(self, session_id: str, data: Dict[str, Any], ttl: Optional[int] = None) -> bool:
        """Store session data"""
        cache_key = f"{self.prefix}{session_id}"
        ttl = ttl or self.default_ttl

        session_data = {
            "session_id": session_id,
            "data": data,
            "updated_at": datetime.now().isoformat()
        }

        return self.cache.set(cache_key, session_data, ttl)

    def load_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Load session data"""
        cache_key = f"{self.prefix}{session_id}"
        session_data = self.cache.get(cache_key)

        if session_data:
            return session_data.get("data", {})

        return None

    def delete_session(self, session_id: str) -> bool:
        """Delete session data"""
        cache_key = f"{self.prefix}{session_id}"
        return self.cache.delete(cache_key)


# Global instances
cache_manager = CacheManager()
search_cache = SearchResultCache(cache_manager)
session_cache = SessionCache(cache_manager)
