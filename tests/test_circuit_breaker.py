"""
Unit Tests for Circuit Breaker
================================
"""

import unittest
import time
from circuit_breaker import CircuitBreaker, CircuitState, CircuitBreakerOpenError, circuit_breaker


class TestCircuitBreaker(unittest.TestCase):
    
    def test_circuit_closed_initially(self):
        """Test circuit starts in closed state"""
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=1)
        self.assertEqual(cb.state, CircuitState.CLOSED)
        self.assertEqual(cb.failure_count, 0)
    
    def test_circuit_opens_after_threshold(self):
        """Test circuit opens after failure threshold"""
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=60)
        
        # Simulate failures
        def failing_func():
            raise ValueError("Test error")
        
        # First 2 failures should not open circuit
        for _ in range(2):
            try:
                cb.call(failing_func)
            except ValueError:
                pass
        
        self.assertEqual(cb.state, CircuitState.CLOSED)
        self.assertEqual(cb.failure_count, 2)
        
        # 3rd failure should open circuit
        try:
            cb.call(failing_func)
        except ValueError:
            pass
        
        self.assertEqual(cb.state, CircuitState.OPEN)
        self.assertEqual(cb.failure_count, 0)  # Reset after opening
    
    def test_circuit_rejects_when_open(self):
        """Test circuit rejects calls when open"""
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=60)
        cb.state = CircuitState.OPEN
        cb.opened_at = time.time()
        
        def any_func():
            return "success"
        
        with self.assertRaises(CircuitBreakerOpenError):
            cb.call(any_func)
    
    def test_circuit_half_open_after_timeout(self):
        """Test circuit transitions to half-open after timeout"""
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=1)
        cb.state = CircuitState.OPEN
        cb.opened_at = time.time() - 2  # 2 seconds ago
        
        # Check state transition
        cb._check_state_transition()
        self.assertEqual(cb.state, CircuitState.HALF_OPEN)
    
    def test_circuit_closes_after_success_in_half_open(self):
        """Test circuit closes after success in half-open"""
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=1)
        cb.state = CircuitState.HALF_OPEN
        cb.success_count = 2  # Threshold is 2
        
        cb._check_state_transition()
        self.assertEqual(cb.state, CircuitState.CLOSED)
    
    def test_circuit_decorator(self):
        """Test circuit breaker decorator"""
        @circuit_breaker(failure_threshold=2, recovery_timeout=1)
        def test_func():
            return "success"
        
        # Should work normally
        result = test_func()
        self.assertEqual(result, "success")
        
        # Should have circuit breaker attached
        self.assertTrue(hasattr(test_func, 'circuit_breaker'))


if __name__ == '__main__':
    unittest.main()

