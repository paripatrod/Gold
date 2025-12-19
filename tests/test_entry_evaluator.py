"""
Unit Tests for Entry Evaluator
================================
"""

import unittest
from unittest.mock import MagicMock, patch
import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Mock MT5
sys.modules['MetaTrader5'] = MagicMock()
sys.modules['mt5'] = MagicMock()

from entry_evaluator import EntrySignalEvaluator, get_entry_type_priority, get_entry_type_description


class TestEntryEvaluator(unittest.TestCase):
    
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
            'rsi': np.random.uniform(30, 70, 100)
        }, index=dates)
        
        # Mock SMC functions
        self.mock_smc_funcs = {
            'find_swing_points': MagicMock(return_value=(2700.0, 2600.0)),
            'get_market_structure': MagicMock(return_value="UPTREND"),
            'find_order_blocks': MagicMock(return_value=([{'top': 2650, 'bottom': 2640}], [])),
            'find_fvg': MagicMock(return_value=([{'top': 2655, 'bottom': 2645}], [])),
            'is_in_buy_ote': MagicMock(return_value=True),
            'is_in_sell_ote': MagicMock(return_value=False),
            'is_in_demand_zone': MagicMock(return_value=(True, {})),
            'is_in_supply_zone': MagicMock(return_value=(False, None)),
            'get_sr_levels': MagicMock(return_value={'s1': 2620.0, 'r1': 2680.0}),
            'detect_bos': MagicMock(return_value={'bos_up': True, 'bos_down': False}),
            'detect_choch': MagicMock(return_value={'choch_bullish': False, 'choch_bearish': False}),
            'detect_liquidity_sweep': MagicMock(return_value=(True, False))
        }
    
    def test_entry_type_priority(self):
        """Test entry type priority ordering"""
        priorities = {
            'AI_HIGH_CONFIDENCE': get_entry_type_priority('AI_HIGH_CONFIDENCE'),
            'STRUCTURE_BREAK': get_entry_type_priority('STRUCTURE_BREAK'),
            'TREND_FOLLOWING': get_entry_type_priority('TREND_FOLLOWING'),
            'STANDARD': get_entry_type_priority('STANDARD')
        }
        
        # AI_HIGH_CONFIDENCE should have highest priority (lowest number)
        self.assertLess(priorities['AI_HIGH_CONFIDENCE'], priorities['STRUCTURE_BREAK'])
        self.assertLess(priorities['STRUCTURE_BREAK'], priorities['TREND_FOLLOWING'])
        self.assertLess(priorities['TREND_FOLLOWING'], priorities['STANDARD'])
    
    def test_entry_type_description(self):
        """Test entry type descriptions"""
        desc = get_entry_type_description('AI_HIGH_CONFIDENCE')
        self.assertIsInstance(desc, str)
        self.assertGreater(len(desc), 0)
    
    @patch('entry_evaluator.EntrySignalEvaluator._get_smc_functions')
    def test_evaluate_entry_high_confidence(self, mock_get_smc):
        """Test entry evaluation with high AI confidence"""
        evaluator = EntrySignalEvaluator()
        mock_get_smc.return_value = self.mock_smc_funcs
        
        # High confidence AI signal
        signal = evaluator.evaluate_entry(
            self.df,
            ai_direction="UP",
            ai_confidence=0.95,
            quality_threshold=5,
            ai_threshold=0.65
        )
        
        # Should generate signal with high priority
        if signal:
            self.assertIn(signal.get('direction'), ['BUY', 'SELL'])
            self.assertGreaterEqual(signal.get('quality', 0), 5)
    
    @patch('entry_evaluator.EntrySignalEvaluator._get_smc_functions')
    def test_evaluate_entry_low_confidence(self, mock_get_smc):
        """Test entry evaluation with low AI confidence"""
        evaluator = EntrySignalEvaluator()
        mock_get_smc.return_value = self.mock_smc_funcs
        
        # Low confidence AI signal
        signal = evaluator.evaluate_entry(
            self.df,
            ai_direction="UP",
            ai_confidence=0.50,
            quality_threshold=7,
            ai_threshold=0.65
        )
        
        # May or may not generate signal depending on SMC alignment
        # Just verify it doesn't crash
        if signal:
            self.assertIn(signal.get('direction'), ['BUY', 'SELL'])


if __name__ == '__main__':
    unittest.main()

