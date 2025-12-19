"""
Circuit Breaker Pattern Implementation
======================================
Prevents cascade failures by stopping requests to failing services
"""

import logging
import time
from enum import Enum
from typing import Callable, Optional, Any
from datetime import datetime, timedelta
from threading import Lock

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    """Circuit breaker states"""
    CLOSED = "closed"  # Normal operation
    OPEN = "open"  # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing if service recovered


class CircuitBreaker:
    """
    Circuit Breaker Pattern Implementation
    
    Prevents cascade failures by:
    - Opening circuit when failure threshold is reached
    - Rejecting requests when circuit is open
    - Testing recovery with half-open state
    - Auto-closing when service recovers
    """
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: int = 60,
        expected_exception: type = Exception,
        name: str = "CircuitBreaker"
    ):
        """
        Initialize Circuit Breaker
        
        Args:
            failure_threshold: Number of failures before opening circuit
            recovery_timeout: Seconds to wait before trying half-open
            expected_exception: Exception type to count as failure
            name: Name for logging
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        self.name = name
        
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time: Optional[datetime] = None
        self.last_success_time: Optional[datetime] = None
        self.opened_at: Optional[datetime] = None
        self.lock = Lock()
        
        # Half-open test threshold
        self.half_open_success_threshold = 2
        self.half_open_failure_threshold = 1
    
    def call(self, func: Callable, *args, **kwargs) -> Any:
        """
        Execute function with circuit breaker protection
        
        Args:
            func: Function to execute
            *args: Function arguments
            **kwargs: Function keyword arguments
            
        Returns:
            Function result
            
        Raises:
            CircuitBreakerOpenError: When circuit is open
            Exception: Original exception from function
        """
        with self.lock:
            # Check if circuit should transition
            self._check_state_transition()
            
            # Reject if circuit is open
            if self.state == CircuitState.OPEN:
                raise CircuitBreakerOpenError(
                    f"Circuit breaker '{self.name}' is OPEN. "
                    f"Opened at {self.opened_at}. "
                    f"Will retry after {self.recovery_timeout}s"
                )
        
        # Execute function
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except self.expected_exception as e:
            self._on_failure()
            raise
        except Exception as e:
            # Unexpected exception - don't count as failure
            logger.warning(f"Circuit breaker '{self.name}': Unexpected exception: {e}")
            raise
    
    def _check_state_transition(self):
        """Check and update circuit breaker state"""
        now = datetime.now()
        
        if self.state == CircuitState.OPEN:
            # Check if recovery timeout has passed
            if self.opened_at and (now - self.opened_at).total_seconds() >= self.recovery_timeout:
                self.state = CircuitState.HALF_OPEN
                self.failure_count = 0
                self.success_count = 0
                logger.info(f"Circuit breaker '{self.name}': Transitioning to HALF_OPEN")
        
        elif self.state == CircuitState.HALF_OPEN:
            # Check if we should close or reopen
            if self.success_count >= self.half_open_success_threshold:
                self.state = CircuitState.CLOSED
                self.failure_count = 0
                self.success_count = 0
                logger.info(f"Circuit breaker '{self.name}': Service recovered, closing circuit")
            elif self.failure_count >= self.half_open_failure_threshold:
                self.state = CircuitState.OPEN
                self.opened_at = now
                self.failure_count = 0
                self.success_count = 0
                logger.warning(f"Circuit breaker '{self.name}': Service still failing, reopening circuit")
    
    def _on_success(self):
        """Handle successful execution"""
        with self.lock:
            self.last_success_time = datetime.now()
            
            if self.state == CircuitState.HALF_OPEN:
                self.success_count += 1
            elif self.state == CircuitState.CLOSED:
                # Reset failure count on success
                if self.failure_count > 0:
                    self.failure_count = 0
    
    def _on_failure(self):
        """Handle failed execution"""
        with self.lock:
            self.last_failure_time = datetime.now()
            self.failure_count += 1
            
            if self.state == CircuitState.CLOSED:
                if self.failure_count >= self.failure_threshold:
                    self.state = CircuitState.OPEN
                    self.opened_at = datetime.now()
                    logger.error(
                        f"Circuit breaker '{self.name}': Opening circuit after {self.failure_count} failures"
                    )
            elif self.state == CircuitState.HALF_OPEN:
                # Failure in half-open immediately reopens
                self.state = CircuitState.OPEN
                self.opened_at = datetime.now()
                logger.warning(f"Circuit breaker '{self.name}': Reopening circuit after failure in half-open")
    
    def reset(self):
        """Manually reset circuit breaker to closed state"""
        with self.lock:
            self.state = CircuitState.CLOSED
            self.failure_count = 0
            self.success_count = 0
            self.last_failure_time = None
            self.opened_at = None
            logger.info(f"Circuit breaker '{self.name}': Manually reset")
    
    def get_state(self) -> dict:
        """Get current circuit breaker state"""
        with self.lock:
            return {
                'state': self.state.value,
                'failure_count': self.failure_count,
                'success_count': self.success_count,
                'last_failure_time': self.last_failure_time.isoformat() if self.last_failure_time else None,
                'last_success_time': self.last_success_time.isoformat() if self.last_success_time else None,
                'opened_at': self.opened_at.isoformat() if self.opened_at else None,
                'name': self.name
            }


class CircuitBreakerOpenError(Exception):
    """Raised when circuit breaker is open"""
    pass


# Decorator for easy use
def circuit_breaker(
    failure_threshold: int = 5,
    recovery_timeout: int = 60,
    expected_exception: type = Exception,
    name: Optional[str] = None
):
    """
    Decorator for circuit breaker pattern
    
    Usage:
        @circuit_breaker(failure_threshold=5, recovery_timeout=60)
        def my_function():
            ...
    """
    def decorator(func: Callable) -> Callable:
        cb_name = name or f"{func.__module__}.{func.__name__}"
        breaker = CircuitBreaker(
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
            expected_exception=expected_exception,
            name=cb_name
        )
        
        def wrapper(*args, **kwargs):
            return breaker.call(func, *args, **kwargs)
        
        wrapper.circuit_breaker = breaker
        return wrapper
    
    return decorator

