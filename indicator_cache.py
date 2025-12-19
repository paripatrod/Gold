"""
Indicator Caching System
========================
Caches calculated indicators to avoid redundant calculations
"""

import logging
import hashlib
import json
from typing import Dict, Optional, Any, Tuple
from datetime import datetime, timedelta
from threading import Lock
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class IndicatorCache:
    """
    Cache for indicators to avoid redundant calculations
    
    Features:
    - Cache by symbol, timeframe, and indicator name
    - Automatic invalidation on new candles
    - Memory-efficient with size limits
    - Thread-safe
    """
    
    def __init__(self, max_size: int = 100, ttl_seconds: int = 300):
        """
        Initialize indicator cache
        
        Args:
            max_size: Maximum number of cached entries
            ttl_seconds: Time-to-live in seconds
        """
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.cache: Dict[str, Dict] = {}
        self.lock = Lock()
        self.access_times: Dict[str, datetime] = {}
    
    def _generate_key(
        self,
        symbol: str,
        timeframe: int,
        indicator_name: str,
        params: Optional[Dict] = None
    ) -> str:
        """
        Generate cache key
        
        Args:
            symbol: Symbol name
            timeframe: Timeframe
            indicator_name: Indicator name
            params: Indicator parameters
            
        Returns:
            Cache key string
        """
        # Create hash of parameters
        params_str = json.dumps(params, sort_keys=True) if params else ""
        params_hash = hashlib.md5(params_str.encode()).hexdigest()[:8]
        
        return f"{symbol}_{timeframe}_{indicator_name}_{params_hash}"
    
    def _get_data_hash(self, df: pd.DataFrame) -> str:
        """
        Generate hash of DataFrame data for cache invalidation
        
        Args:
            df: DataFrame
            
        Returns:
            Hash string
        """
        if df.empty:
            return "empty"
        
        # Hash last few rows (most recent data)
        last_rows = df.tail(10)
        data_str = json.dumps(
            {
                'last_close': float(last_rows['close'].iloc[-1]) if 'close' in last_rows.columns else 0,
                'last_time': str(last_rows.index[-1]) if hasattr(last_rows.index[-1], 'isoformat') else str(last_rows.index[-1]),
                'row_count': len(df)
            },
            sort_keys=True
        )
        return hashlib.md5(data_str.encode()).hexdigest()[:16]
    
    def get(
        self,
        symbol: str,
        timeframe: int,
        indicator_name: str,
        df: pd.DataFrame,
        params: Optional[Dict] = None
    ) -> Optional[Any]:
        """
        Get cached indicator value
        
        Args:
            symbol: Symbol name
            timeframe: Timeframe
            indicator_name: Indicator name
            df: Current DataFrame (for validation)
            params: Indicator parameters
            
        Returns:
            Cached value or None if not found/invalid
        """
        with self.lock:
            key = self._generate_key(symbol, timeframe, indicator_name, params)
            
            if key not in self.cache:
                return None
            
            entry = self.cache[key]
            
            # Check TTL
            if datetime.now() - entry['timestamp'] > timedelta(seconds=self.ttl_seconds):
                del self.cache[key]
                if key in self.access_times:
                    del self.access_times[key]
                return None
            
            # Check if data has changed (new candles)
            current_hash = self._get_data_hash(df)
            if entry.get('data_hash') != current_hash:
                # Data changed, invalidate cache
                del self.cache[key]
                if key in self.access_times:
                    del self.access_times[key]
                return None
            
            # Update access time
            self.access_times[key] = datetime.now()
            
            return entry['value']
    
    def set(
        self,
        symbol: str,
        timeframe: int,
        indicator_name: str,
        df: pd.DataFrame,
        value: Any,
        params: Optional[Dict] = None
    ):
        """
        Cache indicator value
        
        Args:
            symbol: Symbol name
            timeframe: Timeframe
            indicator_name: Indicator name
            df: DataFrame (for hash generation)
            value: Value to cache
            params: Indicator parameters
        """
        with self.lock:
            # Evict old entries if cache is full
            if len(self.cache) >= self.max_size:
                self._evict_oldest()
            
            key = self._generate_key(symbol, timeframe, indicator_name, params)
            data_hash = self._get_data_hash(df)
            
            self.cache[key] = {
                'value': value,
                'timestamp': datetime.now(),
                'data_hash': data_hash,
                'symbol': symbol,
                'timeframe': timeframe,
                'indicator': indicator_name
            }
            self.access_times[key] = datetime.now()
    
    def _evict_oldest(self):
        """Evict least recently used entry"""
        if not self.access_times:
            # Fallback: evict first entry
            if self.cache:
                first_key = next(iter(self.cache))
                del self.cache[first_key]
            return
        
        # Find least recently used
        oldest_key = min(self.access_times.items(), key=lambda x: x[1])[0]
        del self.cache[oldest_key]
        del self.access_times[oldest_key]
    
    def invalidate(
        self,
        symbol: Optional[str] = None,
        timeframe: Optional[int] = None,
        indicator_name: Optional[str] = None
    ):
        """
        Invalidate cache entries
        
        Args:
            symbol: Invalidate for specific symbol (None = all)
            timeframe: Invalidate for specific timeframe (None = all)
            indicator_name: Invalidate for specific indicator (None = all)
        """
        with self.lock:
            keys_to_remove = []
            
            for key, entry in self.cache.items():
                match = True
                
                if symbol and entry['symbol'] != symbol:
                    match = False
                if timeframe and entry['timeframe'] != timeframe:
                    match = False
                if indicator_name and entry['indicator'] != indicator_name:
                    match = False
                
                if match:
                    keys_to_remove.append(key)
            
            for key in keys_to_remove:
                del self.cache[key]
                if key in self.access_times:
                    del self.access_times[key]
    
    def clear(self):
        """Clear all cache entries"""
        with self.lock:
            self.cache.clear()
            self.access_times.clear()
    
    def get_stats(self) -> Dict:
        """Get cache statistics"""
        with self.lock:
            return {
                'size': len(self.cache),
                'max_size': self.max_size,
                'ttl_seconds': self.ttl_seconds,
                'entries': [
                    {
                        'key': key,
                        'symbol': entry['symbol'],
                        'timeframe': entry['timeframe'],
                        'indicator': entry['indicator'],
                        'age_seconds': (datetime.now() - entry['timestamp']).total_seconds()
                    }
                    for key, entry in self.cache.items()
                ]
            }


# Global indicator cache instance
_indicator_cache: Optional[IndicatorCache] = None


def get_indicator_cache() -> IndicatorCache:
    """Get global indicator cache instance"""
    global _indicator_cache
    if _indicator_cache is None:
        _indicator_cache = IndicatorCache()
    return _indicator_cache


def cached_indicator(
    indicator_name: str,
    params: Optional[Dict] = None,
    cache_ttl: int = 300
):
    """
    Decorator for caching indicator calculations
    
    Usage:
        @cached_indicator("rsi", params={'period': 14})
        def calculate_rsi(df):
            ...
    """
    def decorator(func: Callable) -> Callable:
        cache = get_indicator_cache()
        
        def wrapper(df: pd.DataFrame, symbol: str = "", timeframe: int = 0, *args, **kwargs):
            # Try to get from cache
            cached_value = cache.get(symbol, timeframe, indicator_name, df, params)
            if cached_value is not None:
                return cached_value
            
            # Calculate
            value = func(df, *args, **kwargs)
            
            # Cache result
            cache.set(symbol, timeframe, indicator_name, df, value, params)
            
            return value
        
        return wrapper
    
    return decorator

