"""
Unit Tests for Entry Queue
===========================
"""

import unittest
from unittest.mock import MagicMock, patch
from datetime import datetime, timedelta
from entry_queue import EntryQueueManager


class TestEntryQueue(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures"""
        self.queue = EntryQueueManager(max_size=5, timeout_seconds=60)
    
    def test_add_signal(self):
        """Test adding signal to queue"""
        signal = {
            'direction': 'BUY',
            'quality': 10,
            'priority': 1
        }
        
        result = self.queue.add_signal(signal)
        self.assertTrue(result)
        self.assertEqual(self.queue.get_queue_size(), 1)
    
    def test_get_best_signal(self):
        """Test getting best signal from queue"""
        # Add multiple signals with different priorities
        self.queue.add_signal({'direction': 'BUY', 'quality': 8, 'priority': 3})
        self.queue.add_signal({'direction': 'SELL', 'quality': 10, 'priority': 1})
        self.queue.add_signal({'direction': 'BUY', 'quality': 9, 'priority': 2})
        
        best = self.queue.get_best_signal()
        
        # Should get signal with highest priority (lowest number)
        self.assertIsNotNone(best)
        self.assertEqual(best['priority'], 1)
        self.assertEqual(best['direction'], 'SELL')
    
    def test_queue_max_size(self):
        """Test queue respects max size"""
        # Add more signals than max_size
        for i in range(10):
            self.queue.add_signal({
                'direction': 'BUY',
                'quality': i,
                'priority': i
            })
        
        # Should not exceed max_size
        self.assertLessEqual(self.queue.get_queue_size(), 5)
    
    def test_expired_signals_removed(self):
        """Test expired signals are removed"""
        # Add signal with old timestamp
        old_signal = {
            'direction': 'BUY',
            'quality': 10,
            'priority': 1,
            'queue_time': datetime.now() - timedelta(seconds=120)  # 2 minutes ago
        }
        self.queue.queue.append(old_signal)
        
        # Get best signal should remove expired
        self.queue.get_best_signal()
        
        # Old signal should be removed
        self.assertEqual(self.queue.get_queue_size(), 0)
    
    def test_conflict_resolution(self):
        """Test conflict resolution between BUY and SELL"""
        self.queue.add_signal({'direction': 'BUY', 'quality': 8, 'priority': 2})
        self.queue.add_signal({'direction': 'SELL', 'quality': 10, 'priority': 1})
        
        result = self.queue.resolve_conflicts()
        
        # Should keep SELL (higher priority)
        self.assertIsNotNone(result)
        self.assertEqual(result['resolved'], 'SELL')
        self.assertEqual(self.queue.get_queue_size(), 1)
    
    def test_queue_summary(self):
        """Test queue summary"""
        self.queue.add_signal({'direction': 'BUY', 'quality': 10, 'priority': 1})
        self.queue.add_signal({'direction': 'BUY', 'quality': 9, 'priority': 2})
        self.queue.add_signal({'direction': 'SELL', 'quality': 8, 'priority': 3})
        
        summary = self.queue.get_queue_summary()
        
        self.assertEqual(summary['total'], 3)
        self.assertEqual(summary['buy'], 2)
        self.assertEqual(summary['sell'], 1)


if __name__ == '__main__':
    unittest.main()

