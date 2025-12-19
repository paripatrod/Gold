"""
Unit Tests for Retry Handler
=============================
"""

import unittest
import time
from unittest.mock import MagicMock, patch
from retry_handler import RetryHandler, RetryPolicy, RetryPolicies, retry


class TestRetryHandler(unittest.TestCase):
    
    def test_retry_success_first_attempt(self):
        """Test retry succeeds on first attempt"""
        policy = RetryPolicy(max_attempts=3, initial_delay=0.1)
        handler = RetryHandler(policy)
        
        def success_func():
            return "success"
        
        result = handler.execute(success_func)
        self.assertEqual(result, "success")
    
    def test_retry_succeeds_after_failures(self):
        """Test retry succeeds after some failures"""
        policy = RetryPolicy(max_attempts=3, initial_delay=0.1)
        handler = RetryHandler(policy)
        
        call_count = [0]
        
        def flaky_func():
            call_count[0] += 1
            if call_count[0] < 2:
                raise ValueError("Temporary error")
            return "success"
        
        result = handler.execute(flaky_func)
        self.assertEqual(result, "success")
        self.assertEqual(call_count[0], 2)
    
    def test_retry_exhausts_attempts(self):
        """Test retry exhausts all attempts"""
        policy = RetryPolicy(max_attempts=3, initial_delay=0.1)
        handler = RetryHandler(policy)
        
        def always_fail():
            raise ValueError("Always fails")
        
        with self.assertRaises(ValueError):
            handler.execute(always_fail)
    
    def test_exponential_backoff(self):
        """Test exponential backoff calculation"""
        policy = RetryPolicy(
            max_attempts=5,
            initial_delay=1.0,
            max_delay=60.0,
            exponential_base=2.0,
            jitter=False
        )
        
        # Test delays
        self.assertAlmostEqual(policy.calculate_delay(0), 1.0)  # 1.0 * 2^0
        self.assertAlmostEqual(policy.calculate_delay(1), 2.0)  # 1.0 * 2^1
        self.assertAlmostEqual(policy.calculate_delay(2), 4.0)  # 1.0 * 2^2
        self.assertAlmostEqual(policy.calculate_delay(3), 8.0)  # 1.0 * 2^3
    
    def test_max_delay_cap(self):
        """Test max delay cap"""
        policy = RetryPolicy(
            max_attempts=5,
            initial_delay=1.0,
            max_delay=5.0,
            exponential_base=2.0,
            jitter=False
        )
        
        # Should cap at max_delay
        delay = policy.calculate_delay(10)  # Would be 1024 without cap
        self.assertLessEqual(delay, 5.0)
    
    def test_retry_decorator(self):
        """Test retry decorator"""
        call_count = [0]
        
        @retry(max_attempts=3, initial_delay=0.1)
        def flaky_func():
            call_count[0] += 1
            if call_count[0] < 2:
                raise ValueError("Error")
            return "success"
        
        result = flaky_func()
        self.assertEqual(result, "success")
        self.assertEqual(call_count[0], 2)
    
    def test_retry_policies(self):
        """Test pre-configured retry policies"""
        self.assertIsNotNone(RetryPolicies.QUICK)
        self.assertIsNotNone(RetryPolicies.STANDARD)
        self.assertIsNotNone(RetryPolicies.AGGRESSIVE)
        self.assertIsNotNone(RetryPolicies.CONSERVATIVE)
        
        # Check that they have different max_attempts
        self.assertNotEqual(
            RetryPolicies.QUICK.max_attempts,
            RetryPolicies.AGGRESSIVE.max_attempts
        )


if __name__ == '__main__':
    unittest.main()

