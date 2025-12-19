"""
Integration Tests for Trade Execution Flow
===========================================
"""

import unittest
from unittest.mock import MagicMock, patch
import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Mock MT5
sys.modules['MetaTrader5'] = MagicMock()
sys.modules['mt5'] = MagicMock()

from gold_smc_ai_bot import generate_signals, Config
from entry_queue import EntryQueueManager


class TestTradeExecutionFlow(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures"""
        # Create sample DataFrame
        dates = pd.date_range(start='2024-01-01', periods=100, freq='5min')
        self.df = pd.DataFrame({
            'open': np.random.uniform(2600, 2700, 100),
            'high': np.random.uniform(2600, 2700, 100),
            'low': np.random.uniform(2600, 2700, 100),
            'close': np.random.uniform(2600, 2700, 100),
            'tick_volume': np.random.randint(1000, 5000, 100),
            'atr': np.random.uniform(2.0, 5.0, 100),
            'rsi': np.random.uniform(30, 70, 100),
            'ema_8': np.random.uniform(2600, 2700, 100),
            'ema_21': np.random.uniform(2600, 2700, 100)
        }, index=dates)
        
        # Mock config
        self.mock_config = MagicMock()
        self.mock_config.min_quality_score = 7
        self.mock_config.ai_confidence_threshold = 0.65
        self.mock_config.use_entry_queue = True
        self.mock_config.queue_max_size = 10
        self.mock_config.queue_signal_timeout = 300
    
    @patch('gold_smc_ai_bot.config')
    @patch('gold_smc_ai_bot.find_swing_points')
    @patch('gold_smc_ai_bot.get_market_structure')
    @patch('gold_smc_ai_bot.find_order_blocks')
    @patch('gold_smc_ai_bot.find_fvg')
    def test_signal_to_queue_flow(self, mock_fvg, mock_ob, mock_structure, mock_swing, mock_config):
        """Test signal generation to queue flow"""
        mock_config.min_quality_score = 7
        mock_config.ai_confidence_threshold = 0.65
        mock_swing.return_value = (2700.0, 2600.0)
        mock_structure.return_value = "UPTREND"
        mock_ob.return_value = ([{'top': 2650, 'bottom': 2640}], [])
        mock_fvg.return_value = ([{'top': 2655, 'bottom': 2645}], [])
        
        # Generate signal
        signal = generate_signals(
            self.df,
            ai_direction="UP",
            ai_confidence=0.80,
            quality_threshold=7
        )
        
        if signal:
            # Add to queue
            queue = EntryQueueManager()
            queue.add_signal(signal)
            
            # Get from queue
            queued_signal = queue.get_best_signal()
            
            self.assertIsNotNone(queued_signal)
            self.assertEqual(queued_signal['direction'], signal['direction'])
    
    def test_queue_conflict_resolution(self):
        """Test queue conflict resolution"""
        queue = EntryQueueManager()
        
        # Add conflicting signals
        queue.add_signal({
            'direction': 'BUY',
            'quality': 10,
            'priority': 2,
            'queue_time': pd.Timestamp.now()
        })
        queue.add_signal({
            'direction': 'SELL',
            'quality': 9,
            'priority': 1,  # Higher priority
            'queue_time': pd.Timestamp.now()
        })
        
        # Resolve conflicts
        result = queue.resolve_conflicts()
        
        # Should keep SELL (higher priority)
        self.assertIsNotNone(result)
        self.assertEqual(result['resolved'], 'SELL')
        
        # Queue should only have SELL
        summary = queue.get_queue_summary()
        self.assertEqual(summary['sell'], 1)
        self.assertEqual(summary['buy'], 0)


if __name__ == '__main__':
    unittest.main()

