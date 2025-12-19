"""
Enhanced Retry Handler with Exponential Backoff
================================================
Provides retry logic with exponential backoff and configurable policies
"""

import logging
import time
from typing import Callable, Optional, Type, Tuple, Any
from functools import wraps
import random

logger = logging.getLogger(__name__)


class RetryPolicy:
    """Retry policy configuration"""
    
    def __init__(
        self,
        max_attempts: int = 3,
        initial_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0,
        jitter: bool = True,
        retryable_exceptions: Tuple[Type[Exception], ...] = (Exception,)
    ):
        """
        Initialize retry policy
        
        Args:
            max_attempts: Maximum number of retry attempts
            initial_delay: Initial delay in seconds
            max_delay: Maximum delay in seconds
            exponential_base: Base for exponential backoff
            jitter: Add random jitter to delay
            retryable_exceptions: Tuple of exception types to retry
        """
        self.max_attempts = max_attempts
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
        self.jitter = jitter
        self.retryable_exceptions = retryable_exceptions
    
    def calculate_delay(self, attempt: int) -> float:
        """
        Calculate delay for retry attempt
        
        Args:
            attempt: Current attempt number (0-indexed)
            
        Returns:
            Delay in seconds
        """
        # Exponential backoff: delay = initial * (base ^ attempt)
        delay = self.initial_delay * (self.exponential_base ** attempt)
        
        # Cap at max_delay
        delay = min(delay, self.max_delay)
        
        # Add jitter (random 0-25% of delay)
        if self.jitter:
            jitter_amount = delay * 0.25 * random.random()
            delay += jitter_amount
        
        return delay


class RetryHandler:
    """
    Enhanced retry handler with exponential backoff
    """
    
    def __init__(self, policy: Optional[RetryPolicy] = None):
        """
        Initialize retry handler
        
        Args:
            policy: Retry policy (uses default if None)
        """
        self.policy = policy or RetryPolicy()
    
    def execute(
        self,
        func: Callable,
        *args,
        on_retry: Optional[Callable] = None,
        **kwargs
    ) -> Any:
        """
        Execute function with retry logic
        
        Args:
            func: Function to execute
            *args: Function arguments
            on_retry: Optional callback called before each retry
            **kwargs: Function keyword arguments
            
        Returns:
            Function result
            
        Raises:
            Last exception if all retries fail
        """
        last_exception = None
        
        for attempt in range(self.policy.max_attempts):
            try:
                return func(*args, **kwargs)
            except self.policy.retryable_exceptions as e:
                last_exception = e
                
                # Don't retry on last attempt
                if attempt < self.policy.max_attempts - 1:
                    delay = self.policy.calculate_delay(attempt)
                    
                    logger.warning(
                        f"Retry attempt {attempt + 1}/{self.policy.max_attempts} "
                        f"for {func.__name__} after {delay:.2f}s: {e}"
                    )
                    
                    # Call retry callback if provided
                    if on_retry:
                        try:
                            on_retry(attempt + 1, delay, e)
                        except Exception as callback_error:
                            logger.warning(f"Retry callback error: {callback_error}")
                    
                    time.sleep(delay)
                else:
                    logger.error(
                        f"All {self.policy.max_attempts} retry attempts failed for {func.__name__}"
                    )
        
        # All retries exhausted
        raise last_exception


def retry(
    max_attempts: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    jitter: bool = True,
    retryable_exceptions: Tuple[Type[Exception], ...] = (Exception,),
    on_retry: Optional[Callable] = None
):
    """
    Decorator for retry logic with exponential backoff
    
    Usage:
        @retry(max_attempts=3, initial_delay=1.0)
        def my_function():
            ...
    """
    def decorator(func: Callable) -> Callable:
        policy = RetryPolicy(
            max_attempts=max_attempts,
            initial_delay=initial_delay,
            max_delay=max_delay,
            exponential_base=exponential_base,
            jitter=jitter,
            retryable_exceptions=retryable_exceptions
        )
        handler = RetryHandler(policy)
        
        @wraps(func)
        def wrapper(*args, **kwargs):
            return handler.execute(func, *args, on_retry=on_retry, **kwargs)
        
        return wrapper
    
    return decorator


# Pre-configured retry policies
class RetryPolicies:
    """Pre-configured retry policies"""
    
    # Quick retry for fast operations
    QUICK = RetryPolicy(
        max_attempts=3,
        initial_delay=0.5,
        max_delay=5.0,
        exponential_base=2.0
    )
    
    # Standard retry for normal operations
    STANDARD = RetryPolicy(
        max_attempts=3,
        initial_delay=1.0,
        max_delay=30.0,
        exponential_base=2.0
    )
    
    # Aggressive retry for critical operations
    AGGRESSIVE = RetryPolicy(
        max_attempts=5,
        initial_delay=1.0,
        max_delay=60.0,
        exponential_base=2.0
    )
    
    # Conservative retry for non-critical operations
    CONSERVATIVE = RetryPolicy(
        max_attempts=2,
        initial_delay=2.0,
        max_delay=10.0,
        exponential_base=1.5
    )

