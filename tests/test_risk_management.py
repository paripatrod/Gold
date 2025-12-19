"""
Unit Tests for Risk Management
================================
"""

import unittest
from unittest.mock import MagicMock, patch
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Mock MT5
sys.modules['MetaTrader5'] = MagicMock()
sys.modules['mt5'] = MagicMock()

from risk_manager import (
    check_spread,
    check_daily_loss_limit,
    check_max_drawdown,
    check_min_balance,
    can_trade,
    calculate_dynamic_lot_size
)


class TestRiskManagement(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures"""
        # Mock config
        self.mock_config = MagicMock()
        self.mock_config.use_spread_filter = True
        self.mock_config.max_spread_points = 50.0
        self.mock_config.use_daily_loss_limit = True
        self.mock_config.max_daily_loss_percent = 5.0
        self.mock_config.use_max_drawdown = True
        self.mock_config.max_drawdown_percent = 15.0
        self.mock_config.min_balance_to_trade = 10.0
        self.mock_config.risk_per_trade_percent = 1.0
        self.mock_config.min_lot_size = 0.01
        self.mock_config.max_lot_size = 0.05
        
        # Patch config
        self.config_patcher = patch('risk_manager._get_config', return_value=self.mock_config)
        self.config_patcher.start()
    
    def tearDown(self):
        """Clean up"""
        self.config_patcher.stop()
    
    @patch('risk_manager.mt5')
    def test_check_spread_pass(self, mock_mt5):
        """Test spread check passing"""
        mock_mt5.symbol_info.return_value = MagicMock(spread=30)
        
        can_trade, spread = check_spread("XAUUSD")
        self.assertTrue(can_trade)
        self.assertEqual(spread, 30)
    
    @patch('risk_manager.mt5')
    def test_check_spread_fail(self, mock_mt5):
        """Test spread check failing"""
        mock_mt5.symbol_info.return_value = MagicMock(spread=60)
        
        can_trade, spread = check_spread("XAUUSD")
        self.assertFalse(can_trade)
        self.assertEqual(spread, 60)
    
    @patch('risk_manager._get_trade_logger')
    def test_check_daily_loss_limit_pass(self, mock_get_logger):
        """Test daily loss limit check passing"""
        mock_logger = MagicMock()
        mock_logger.get_daily_pnl.return_value = -100.0  # -$100 loss
        mock_get_logger.return_value = mock_logger
        
        # Mock account balance
        with patch('risk_manager.mt5') as mock_mt5:
            mock_mt5.account_info.return_value = MagicMock(balance=10000.0)
            
            can_trade, loss = check_daily_loss_limit()
            self.assertTrue(can_trade)  # -1% loss, under 5% limit
    
    @patch('risk_manager._get_trade_logger')
    def test_check_daily_loss_limit_fail(self, mock_get_logger):
        """Test daily loss limit check failing"""
        mock_logger = MagicMock()
        mock_logger.get_daily_pnl.return_value = -600.0  # -$600 loss
        mock_get_logger.return_value = mock_logger
        
        # Mock account balance
        with patch('risk_manager.mt5') as mock_mt5:
            mock_mt5.account_info.return_value = MagicMock(balance=10000.0)
            
            can_trade, loss = check_daily_loss_limit()
            self.assertFalse(can_trade)  # -6% loss, over 5% limit
    
    @patch('risk_manager.mt5')
    def test_check_max_drawdown_pass(self, mock_mt5):
        """Test max drawdown check passing"""
        mock_mt5.account_info.return_value = MagicMock(balance=10000.0, equity=9500.0)
        
        can_trade, dd = check_max_drawdown()
        self.assertTrue(can_trade)  # 5% drawdown, under 15% limit
    
    @patch('risk_manager.mt5')
    def test_check_max_drawdown_fail(self, mock_mt5):
        """Test max drawdown check failing"""
        mock_mt5.account_info.return_value = MagicMock(balance=10000.0, equity=8000.0)
        
        can_trade, dd = check_max_drawdown()
        self.assertFalse(can_trade)  # 20% drawdown, over 15% limit
    
    @patch('risk_manager.mt5')
    def test_check_min_balance_pass(self, mock_mt5):
        """Test min balance check passing"""
        mock_mt5.account_info.return_value = MagicMock(balance=100.0)
        
        can_trade, balance = check_min_balance()
        self.assertTrue(can_trade)
    
    @patch('risk_manager.mt5')
    def test_check_min_balance_fail(self, mock_mt5):
        """Test min balance check failing"""
        mock_mt5.account_info.return_value = MagicMock(balance=5.0)
        
        can_trade, balance = check_min_balance()
        self.assertFalse(can_trade)
    
    def test_calculate_dynamic_lot_size(self):
        """Test dynamic lot size calculation"""
        # Test with normal conditions
        lot_size = calculate_dynamic_lot_size(sl_pips=50.0, adx=25.0, atr_z=0.5)
        self.assertGreater(lot_size, 0)
        self.assertLessEqual(lot_size, self.mock_config.max_lot_size)
        self.assertGreaterEqual(lot_size, self.mock_config.min_lot_size)
    
    def test_calculate_dynamic_lot_size_high_volatility(self):
        """Test lot size with high volatility"""
        # High volatility should reduce lot size
        lot_size_high_vol = calculate_dynamic_lot_size(sl_pips=50.0, adx=25.0, atr_z=2.0)
        lot_size_normal = calculate_dynamic_lot_size(sl_pips=50.0, adx=25.0, atr_z=0.5)
        
        # High volatility should result in smaller lot size
        self.assertLessEqual(lot_size_high_vol, lot_size_normal)


if __name__ == '__main__':
    unittest.main()

