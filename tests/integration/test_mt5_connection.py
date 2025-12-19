"""
Integration Tests for MT5 Connection
====================================
"""

import unittest
from unittest.mock import MagicMock, patch
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Mock MT5
sys.modules['MetaTrader5'] = MagicMock()
sys.modules['mt5'] = MagicMock()

from mt5_connection import MT5ConnectionManager


class TestMT5ConnectionIntegration(unittest.TestCase):
    
    @patch('mt5_connection.mt5')
    def test_connection_success(self, mock_mt5):
        """Test successful connection"""
        mock_mt5.initialize.return_value = True
        mock_mt5.account_info.return_value = MagicMock(
            login=12345,
            balance=10000.0,
            leverage=3000,
            server="TestServer"
        )
        
        manager = MT5ConnectionManager()
        result = manager.connect()
        
        self.assertTrue(result)
        self.assertTrue(manager.is_connected)
    
    @patch('mt5_connection.mt5')
    def test_connection_retry(self, mock_mt5):
        """Test connection retry on failure"""
        call_count = [0]
        
        def mock_init():
            call_count[0] += 1
            if call_count[0] < 2:
                return False
            return True
        
        mock_mt5.initialize.side_effect = mock_init
        mock_mt5.account_info.return_value = MagicMock(login=12345, balance=10000.0)
        
        manager = MT5ConnectionManager(max_retries=3, retry_delay=0.1)
        result = manager.connect()
        
        self.assertTrue(result)
        self.assertGreater(call_count[0], 1)
    
    @patch('mt5_connection.mt5')
    def test_health_check(self, mock_mt5):
        """Test health check mechanism"""
        mock_mt5.initialize.return_value = True
        mock_mt5.account_info.return_value = MagicMock(login=12345)
        
        manager = MT5ConnectionManager(health_check_interval=1)
        manager.connect()
        
        # Simulate health check
        manager._check_health()
        
        # Should still be connected
        self.assertTrue(manager.is_connected)


if __name__ == '__main__':
    unittest.main()

