# app/memory/cache.py

import hashlib
import re
from typing import Any, Dict, List, Optional
from datetime import datetime, timedelta
from loguru import logger

from app.memory.store import JSONStore


class ResearchCache:
    """
    Caches research results to avoid redundant searches.

    HOW IT WORKS:
    1. Hash the query → unique cache key
    2. Before researching → check if key exists in cache
    3. If found and not expired → return cached result (fast!)
    4. If not found → run full research → save result to cache

    WHY THIS MATTERS:
    - "What is machine learning?" asked 100 times = 1 API call, not 100
    - Dramatically reduces latency for repeated/similar queries
    - Saves Groq API quota

    CACHE EXPIRY:
    - Research results expire after N hours (configurable)
    - Expired results trigger fresh research
    - Current info (news, prices) gets shorter TTL

    Usage:
        cache = ResearchCache()

        # Check cache before researching
        cached = cache.get("What is machine learning?")
        if cached:
            return cached["result"]

        # ... run research ...

        # Save to cache after researching
        cache.set("What is machine learning?", result, ttl_hours=24)
    """

    # Default cache durations
    DEFAULT_TTL_HOURS = 24          # General research: 24 hours
    CURRENT_INFO_TTL_HOURS = 2      # Current events/news: 2 hours
    STABLE_INFO_TTL_HOURS = 168     # Stable facts (history, science): 7 days

    def __init__(self):
        self.store = JSONStore("research_cache")
        logger.info("✅ ResearchCache initialized")

    # ─────────────────────────────────────────────────────
    # Core Cache Operations
    # ─────────────────────────────────────────────────────

    def get(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Look up a cached result for a query.

        Args:
            query: The research query

        Returns:
            The cached result dict, or None if not found/expired
        """
        cache_key = self._make_key(query)
        record = self.store.get(cache_key)

        if not record:
            logger.debug(f"⬜ Cache MISS: {query[:50]}")
            return None

        # Check if cache has expired
        if self._is_expired(record):
            logger.debug(f"⏰ Cache EXPIRED: {query[:50]}")
            self.store.delete(cache_key)  # Clean up expired entry
            return None

        logger.info(f"✅ Cache HIT: {query[:50]}")
        return record

    def set(
        self,
        query: str,
        result: Dict[str, Any],
        ttl_hours: Optional[float] = None,
        requires_current_info: bool = False,
    ) -> str:
        """
        Save a research result to the cache.

        Args:
            query: The research query (used as cache key)
            result: The research result to cache
            ttl_hours: How long to keep this (None = use smart default)
            requires_current_info: If True, use shorter TTL

        Returns:
            The cache key
        """
        cache_key = self._make_key(query)

        # Smart TTL selection
        if ttl_hours is None:
            if requires_current_info:
                ttl_hours = self.CURRENT_INFO_TTL_HOURS
            else:
                ttl_hours = self.DEFAULT_TTL_HOURS

        # Calculate expiry time
        expires_at = (
            datetime.utcnow() + timedelta(hours=ttl_hours)
        ).isoformat()

        self.store.save(cache_key, {
            "cache_key": cache_key,
            "query": query,
            "normalized_query": self._normalize(query),
            "result": result,
            "ttl_hours": ttl_hours,
            "expires_at": expires_at,
            "hit_count": 0,
        })

        logger.info(
            f"💾 Cached: {query[:50]} | "
            f"ttl={ttl_hours}h | "
            f"expires={expires_at[:16]}"
        )
        return cache_key

    def increment_hits(self, query: str):
        """Track how many times a cached result was used."""
        cache_key = self._make_key(query)
        record = self.store.get(cache_key)
        if record:
            record["hit_count"] = record.get("hit_count", 0) + 1
            self.store.save(cache_key, record)

    def invalidate(self, query: str) -> bool:
        """Manually remove a cached result (force fresh research)."""
        cache_key = self._make_key(query)
        deleted = self.store.delete(cache_key)
        if deleted:
            logger.info(f"🗑️  Cache invalidated: {query[:50]}")
        return deleted

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        all_records = self.store.find(limit=9999)
        total = len(all_records)
        expired = sum(1 for r in all_records if self._is_expired(r))
        total_hits = sum(r.get("hit_count", 0) for r in all_records)

        return {
            "total_entries": total,
            "active_entries": total - expired,
            "expired_entries": expired,
            "total_cache_hits": total_hits,
            "most_accessed": sorted(
                all_records,
                key=lambda r: r.get("hit_count", 0),
                reverse=True,
            )[:5],
        }

    def clear_expired(self) -> int:
        """Remove all expired cache entries. Call periodically."""
        all_records = self.store.find(limit=9999)
        deleted = 0
        for record in all_records:
            if self._is_expired(record):
                self.store.delete(record["cache_key"])
                deleted += 1

        if deleted:
            logger.info(f"🧹 Cleared {deleted} expired cache entries")
        return deleted

    # ─────────────────────────────────────────────────────
    # Private Helpers
    # ─────────────────────────────────────────────────────

    def _make_key(self, query: str) -> str:
        """
        Convert a query string into a stable cache key.

        We normalize first (lowercase, strip spaces) so:
        "What is RAG?" and "what is rag?" → same cache key ✅
        """
        normalized = self._normalize(query)
        # MD5 hash gives us a short, consistent key
        return hashlib.md5(normalized.encode()).hexdigest()

    def _normalize(self, query: str) -> str:
        """
        Normalize a query for consistent cache lookups.
        "What IS machine Learning??" → "what is machine learning"
        """
        query = query.lower().strip()
        query = re.sub(r'[^\w\s]', '', query)   # Remove punctuation
        query = re.sub(r'\s+', ' ', query)       # Collapse whitespace
        return query

    def _is_expired(self, record: Dict) -> bool:
        """Check if a cache record has passed its expiry time."""
        expires_at = record.get("expires_at")
        if not expires_at:
            return True  # No expiry set → treat as expired
        try:
            expiry = datetime.fromisoformat(expires_at)
            return datetime.utcnow() > expiry
        except (ValueError, TypeError):
            return True  # Bad date format → treat as expired


# ─────────────────────────────────────────────────────────────────────────────
# Singleton
# ─────────────────────────────────────────────────────────────────────────────
research_cache = ResearchCache()