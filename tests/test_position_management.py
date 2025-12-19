"""
Unit Tests for Position Management
===================================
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

from position_manager import (
    calculate_dynamic_sl_tp,
    calculate_trailing_levels,
    calculate_momentum_trailing,
    calculate_time_trailing,
    PartialProfitManager
)


class TestPositionManagement(unittest.TestCase):
    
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
            'atr': np.random.uniform(2.0, 5.0, 100)
        }, index=dates)
        
        # Mock config
        self.mock_config = MagicMock()
        self.mock_config.use_multiple_trailing_levels = True
        self.mock_config.trailing_level_1r = 0.3
        self.mock_config.trailing_level_2r = 0.5
        self.mock_config.trailing_level_3r = 0.7
        self.mock_config.use_momentum_trailing = True
        self.mock_config.momentum_threshold = 1.5
        self.mock_config.use_time_trailing = True
        self.mock_config.early_trailing = 0.3
        self.mock_config.mid_trailing = 0.5
        self.mock_config.late_trailing = 0.7
        
        # Patch config
        self.config_patcher = patch('position_manager._get_config', return_value=self.mock_config)
        self.config_patcher.start()
    
    def tearDown(self):
        """Clean up"""
        self.config_patcher.stop()
    
    def test_calculate_dynamic_sl_tp_buy(self):
        """Test dynamic SL/TP calculation for BUY"""
        entry_price = 2650.0
        
        sl, tp = calculate_dynamic_sl_tp(self.df, "BUY", entry_price, "TRENDING")
        
        self.assertLess(sl, entry_price)
        self.assertGreater(tp, entry_price)
        self.assertGreater(tp - entry_price, entry_price - sl)  # TP should be wider than SL
    
    def test_calculate_dynamic_sl_tp_sell(self):
        """Test dynamic SL/TP calculation for SELL"""
        entry_price = 2650.0
        
        sl, tp = calculate_dynamic_sl_tp(self.df, "SELL", entry_price, "TRENDING")
        
        self.assertGreater(sl, entry_price)
        self.assertLess(tp, entry_price)
        self.assertGreater(sl - entry_price, entry_price - tp)  # SL should be wider than TP
    
    def test_calculate_trailing_levels_1r(self):
        """Test trailing levels at 1R"""
        current_atr = 5.0
        profit_r = 1.5  # 1.5R profit
        
        trailing_dist = calculate_trailing_levels(profit_r, current_atr, self.mock_config)
        
        # Should use 1R level (0.3 ATR)
        expected = current_atr * 0.3
        self.assertAlmostEqual(trailing_dist, expected, places=1)
    
    def test_calculate_trailing_levels_2r(self):
        """Test trailing levels at 2R"""
        current_atr = 5.0
        profit_r = 2.5  # 2.5R profit
        
        trailing_dist = calculate_trailing_levels(profit_r, current_atr, self.mock_config)
        
        # Should use 2R level (0.5 ATR)
        expected = current_atr * 0.5
        self.assertAlmostEqual(trailing_dist, expected, places=1)
    
    def test_calculate_trailing_levels_3r(self):
        """Test trailing levels at 3R+"""
        current_atr = 5.0
        profit_r = 4.0  # 4R profit
        
        trailing_dist = calculate_trailing_levels(profit_r, current_atr, self.mock_config)
        
        # Should use 3R+ level (0.7 ATR)
        expected = current_atr * 0.7
        self.assertAlmostEqual(trailing_dist, expected, places=1)
    
    def test_calculate_momentum_trailing_strong(self):
        """Test momentum trailing with strong momentum"""
        # Create DataFrame with strong momentum
        df_strong = self.df.copy()
        df_strong.loc[df_strong.index[-3:], 'close'] = df_strong['close'].iloc[-4] + np.array([1.0, 2.0, 3.0]) * 5.0
        
        current_price = df_strong['close'].iloc[-1]
        entry_price = df_strong['close'].iloc[-10]
        current_atr = df_strong['atr'].iloc[-1]
        
        trailing_dist = calculate_momentum_trailing(
            df_strong, current_price, entry_price, "BUY", current_atr, self.mock_config
        )
        
        # Strong momentum should use wider trailing (0.7 ATR)
        self.assertGreaterEqual(trailing_dist, current_atr * 0.5)
    
    def test_calculate_time_trailing_early(self):
        """Test time-based trailing for early position"""
        position_time = int((pd.Timestamp.now() - pd.Timedelta(minutes=30)).timestamp())
        current_atr = 5.0
        
        trailing_dist = calculate_time_trailing(position_time, current_atr, self.mock_config)
        
        # Early position should use tight trailing (0.3 ATR)
        expected = current_atr * 0.3
        self.assertAlmostEqual(trailing_dist, expected, places=1)
    
    def test_calculate_time_trailing_late(self):
        """Test time-based trailing for late position"""
        position_time = int((pd.Timestamp.now() - pd.Timedelta(hours=5)).timestamp())
        current_atr = 5.0
        
        trailing_dist = calculate_time_trailing(position_time, current_atr, self.mock_config)
        
        # Late position should use wide trailing (0.7 ATR)
        expected = current_atr * 0.7
        self.assertAlmostEqual(trailing_dist, expected, places=1)
    
    def test_partial_profit_manager(self):
        """Test partial profit manager"""
        manager = PartialProfitManager()
        ticket = 12345
        
        # Check initial state
        self.assertFalse(manager.has_partial_close(ticket, '1r'))
        
        # Mark partial close
        manager.mark_partial_close(ticket, '1r')
        self.assertTrue(manager.has_partial_close(ticket, '1r'))
        self.assertFalse(manager.has_partial_close(ticket, '2r'))
        
        # Remove ticket
        manager.remove_ticket(ticket)
        self.assertFalse(manager.has_partial_close(ticket, '1r'))


if __name__ == '__main__':
    unittest.main()

