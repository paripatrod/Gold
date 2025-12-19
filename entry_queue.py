"""
Entry Queue Management Module
=============================
Manages entry signals queue with:
- Priority-based queue
- Entry timing optimization
- Conflict resolution
- Signal expiration
"""

import logging
from typing import Dict, Optional, List
from datetime import datetime, timedelta
from collections import deque
import threading

logger = logging.getLogger(__name__)

# Lazy imports
def _get_config():
    try:
        from gold_smc_ai_bot import config
        return config
    except ImportError:
        return None

def _get_candles():
    try:
        from gold_smc_ai_bot import get_candles
        return get_candles
    except ImportError:
        return None

def _get_calculate_indicators():
    try:
        from gold_smc_ai_bot import calculate_indicators
        return calculate_indicators
    except ImportError:
        return None


class EntryQueueManager:
    """
    Manages entry signals queue with priority, timing, and conflict resolution
    """
    
    def __init__(self, max_size: int = 10, timeout_seconds: int = 300):
        """
        Initialize Entry Queue Manager
        
        Args:
            max_size: Maximum signals in queue
            timeout_seconds: Signal timeout in seconds
        """
        self.queue = deque(maxlen=max_size)
        self.timeout_seconds = timeout_seconds
        self.lock = threading.Lock()
        self.cfg = _get_config()
    
    def add_signal(self, signal: dict) -> bool:
        """
        Add signal to queue
        
        Args:
            signal: Signal dictionary with direction, quality, priority, etc.
            
        Returns:
            True if added successfully
        """
        if not signal:
            return False
        
        try:
            with self.lock:
                # Add timestamp
                signal['queue_time'] = datetime.now()
                signal['queue_id'] = id(signal)  # Unique ID
                
                # Remove expired signals first
                self.remove_expired()
                
                # Check if queue is full
                if len(self.queue) >= self.queue.maxlen:
                    # Remove lowest priority signal
                    self.queue = deque(
                        sorted(self.queue, key=lambda x: (
                            x.get('priority', 99),
                            -x.get('quality', 0)
                        ))[:self.queue.maxlen - 1],
                        maxlen=self.queue.maxlen
                    )
                
                self.queue.append(signal)
                logger.debug(f"📥 Signal added to queue: {signal.get('direction')} (Quality: {signal.get('quality', 0)}, Priority: {signal.get('priority', 99)})")
                return True
        except Exception as e:
            logger.error(f"Error adding signal to queue: {e}")
            return False
    
    def get_best_signal(self) -> Optional[dict]:
        """
        Get best signal from queue based on priority and quality
        
        Returns:
            Best signal or None
        """
        try:
            with self.lock:
                # Remove expired signals
                self.remove_expired()
                
                if not self.queue:
                    return None
                
                # Sort by priority (lower = better), then quality (higher = better)
                sorted_signals = sorted(
                    self.queue,
                    key=lambda x: (x.get('priority', 99), -x.get('quality', 0))
                )
                
                best_signal = sorted_signals[0]
                
                # Check if signal is ready (timing optimization)
                if self.should_wait_for_entry(best_signal):
                    return None  # Not ready yet
                
                # Remove from queue
                self.queue.remove(best_signal)
                
                logger.debug(f"📤 Best signal retrieved: {best_signal.get('direction')} (Quality: {best_signal.get('quality', 0)}, Priority: {best_signal.get('priority', 99)})")
                return best_signal
        except Exception as e:
            logger.error(f"Error getting best signal: {e}")
            return None
    
    def remove_expired(self):
        """Remove expired signals from queue"""
        try:
            now = datetime.now()
            expired = []
            
            for signal in self.queue:
                queue_time = signal.get('queue_time')
                if queue_time:
                    age = (now - queue_time).total_seconds()
                    if age > self.timeout_seconds:
                        expired.append(signal)
            
            for signal in expired:
                self.queue.remove(signal)
                logger.debug(f"⏰ Expired signal removed: {signal.get('direction')} (Age: {(now - signal.get('queue_time')).total_seconds():.0f}s)")
        except Exception as e:
            logger.error(f"Error removing expired signals: {e}")
    
    def should_wait_for_entry(self, signal: dict) -> bool:
        """
        Check if should wait for better entry timing
        
        Args:
            signal: Signal dictionary
            
        Returns:
            True if should wait, False if ready to enter
        """
        if not self.cfg:
            return False
        
        # If breakout entry is enabled and signal is structure break, enter immediately
        if self.cfg.use_breakout_entry:
            entry_type = signal.get('entry_type', '')
            if entry_type in ['STRUCTURE_BREAK', 'BOS', 'CHoCH']:
                return False  # Enter immediately on breakout
        
        # If pullback entry is enabled, check if we should wait
        if self.cfg.use_pullback_entry:
            # For high quality signals, wait for pullback
            quality = signal.get('quality', 0)
            if quality >= 10:  # High quality signal
                # Check signal age - if too new, wait a bit
                queue_time = signal.get('queue_time')
                if queue_time:
                    age_seconds = (datetime.now() - queue_time).total_seconds()
                    if age_seconds < 30:  # Wait at least 30 seconds for pullback
                        return True
        
        return False  # Ready to enter
    
    def check_conflicts(self) -> Optional[dict]:
        """
        Check for conflicts in queue (BUY vs SELL)
        
        Returns:
            Conflict resolution result or None
        """
        try:
            with self.lock:
                buy_signals = [s for s in self.queue if s.get('direction') == 'BUY']
                sell_signals = [s for s in self.queue if s.get('direction') == 'SELL']
                
                if not buy_signals or not sell_signals:
                    return None  # No conflict
                
                # Get best of each
                best_buy = max(buy_signals, key=lambda x: (
                    -x.get('priority', 99),
                    x.get('quality', 0)
                ))
                best_sell = max(sell_signals, key=lambda x: (
                    -x.get('priority', 99),
                    x.get('quality', 0)
                ))
                
                # Resolve conflict: choose higher priority, then higher quality
                buy_score = (-best_buy.get('priority', 99), best_buy.get('quality', 0))
                sell_score = (-best_sell.get('priority', 99), best_sell.get('quality', 0))
                
                if buy_score > sell_score:
                    # Remove all SELL signals
                    for signal in sell_signals:
                        if signal in self.queue:
                            self.queue.remove(signal)
                    logger.info(f"🔀 Conflict resolved: BUY signal kept (Priority: {best_buy.get('priority')}, Quality: {best_buy.get('quality')})")
                    return {'resolved': 'BUY', 'removed': len(sell_signals)}
                elif sell_score > buy_score:
                    # Remove all BUY signals
                    for signal in buy_signals:
                        if signal in self.queue:
                            self.queue.remove(signal)
                    logger.info(f"🔀 Conflict resolved: SELL signal kept (Priority: {best_sell.get('priority')}, Quality: {best_sell.get('quality')})")
                    return {'resolved': 'SELL', 'removed': len(buy_signals)}
                else:
                    # Tie - keep both but log warning
                    logger.warning(f"⚠️ Conflict tie: Both BUY and SELL have same priority/quality")
                    return {'resolved': 'TIE', 'removed': 0}
        except Exception as e:
            logger.error(f"Error checking conflicts: {e}")
            return None
    
    def resolve_conflicts(self):
        """Resolve conflicts in queue"""
        return self.check_conflicts()
    
    def get_queue_size(self) -> int:
        """Get current queue size"""
        with self.lock:
            return len(self.queue)
    
    def clear(self):
        """Clear all signals from queue"""
        with self.lock:
            self.queue.clear()
            logger.info("🗑️ Entry queue cleared")
    
    def get_queue_summary(self) -> dict:
        """Get queue summary"""
        with self.lock:
            buy_count = sum(1 for s in self.queue if s.get('direction') == 'BUY')
            sell_count = sum(1 for s in self.queue if s.get('direction') == 'SELL')
            
            return {
                'total': len(self.queue),
                'buy': buy_count,
                'sell': sell_count,
                'max_size': self.queue.maxlen
            }

