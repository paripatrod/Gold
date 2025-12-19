"""
Metrics Collection System
=========================
Collects and stores performance metrics for monitoring
"""

import logging
import time
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from collections import defaultdict, deque
from threading import Lock
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class Metric:
    """Metric data structure"""
    name: str
    value: float
    metric_type: str  # gauge, counter, histogram
    timestamp: datetime
    labels: Dict[str, str]
    metadata: Optional[Dict] = None


class MetricsCollector:
    """
    Collects and stores metrics for monitoring
    
    Metric Types:
    - gauge: Current value (e.g., current balance)
    - counter: Incrementing value (e.g., total trades)
    - histogram: Distribution of values (e.g., trade profit distribution)
    """
    
    def __init__(self, max_history: int = 1000):
        """
        Initialize metrics collector
        
        Args:
            max_history: Maximum number of metrics to keep in memory
        """
        self.max_history = max_history
        self.metrics: deque = deque(maxlen=max_history)
        self.counters: Dict[str, float] = defaultdict(float)
        self.gauges: Dict[str, float] = {}
        self.histograms: Dict[str, List[float]] = defaultdict(list)
        self.lock = Lock()
        
        # Performance tracking
        self.function_timings: Dict[str, List[float]] = defaultdict(list)
    
    def record_gauge(self, name: str, value: float, labels: Optional[Dict[str, str]] = None, metadata: Optional[Dict] = None):
        """
        Record gauge metric (current value)
        
        Args:
            name: Metric name
            value: Current value
            labels: Optional labels for filtering
            metadata: Optional metadata
        """
        with self.lock:
            self.gauges[name] = value
            metric = Metric(
                name=name,
                value=value,
                metric_type="gauge",
                timestamp=datetime.now(),
                labels=labels or {},
                metadata=metadata
            )
            self.metrics.append(metric)
    
    def increment_counter(self, name: str, value: float = 1.0, labels: Optional[Dict[str, str]] = None):
        """
        Increment counter metric
        
        Args:
            name: Metric name
            value: Increment value
            labels: Optional labels
        """
        with self.lock:
            self.counters[name] += value
            metric = Metric(
                name=name,
                value=self.counters[name],
                metric_type="counter",
                timestamp=datetime.now(),
                labels=labels or {},
                metadata=None
            )
            self.metrics.append(metric)
    
    def record_histogram(self, name: str, value: float, labels: Optional[Dict[str, str]] = None, max_samples: int = 100):
        """
        Record histogram metric (distribution)
        
        Args:
            name: Metric name
            value: Value to record
            labels: Optional labels
            max_samples: Maximum samples to keep
        """
        with self.lock:
            self.histograms[name].append(value)
            if len(self.histograms[name]) > max_samples:
                self.histograms[name] = self.histograms[name][-max_samples:]
            
            metric = Metric(
                name=name,
                value=value,
                metric_type="histogram",
                timestamp=datetime.now(),
                labels=labels or {},
                metadata={'sample_count': len(self.histograms[name])}
            )
            self.metrics.append(metric)
    
    def record_timing(self, function_name: str, duration: float):
        """
        Record function execution time
        
        Args:
            function_name: Function name
            duration: Duration in seconds
        """
        with self.lock:
            self.function_timings[function_name].append(duration)
            if len(self.function_timings[function_name]) > 100:
                self.function_timings[function_name] = self.function_timings[function_name][-100:]
            
            self.record_histogram(f"function_duration_{function_name}", duration)
    
    def get_metric(self, name: str, metric_type: Optional[str] = None) -> Optional[float]:
        """
        Get current metric value
        
        Args:
            name: Metric name
            metric_type: Metric type filter
            
        Returns:
            Current value or None
        """
        with self.lock:
            if metric_type == "gauge" or metric_type is None:
                if name in self.gauges:
                    return self.gauges[name]
            
            if metric_type == "counter" or metric_type is None:
                if name in self.counters:
                    return self.counters[name]
            
            return None
    
    def get_histogram_stats(self, name: str) -> Optional[Dict]:
        """
        Get histogram statistics
        
        Args:
            name: Histogram name
            
        Returns:
            Statistics dictionary or None
        """
        with self.lock:
            if name not in self.histograms or not self.histograms[name]:
                return None
            
            values = self.histograms[name]
            return {
                'count': len(values),
                'min': min(values),
                'max': max(values),
                'mean': sum(values) / len(values),
                'median': sorted(values)[len(values) // 2] if values else 0,
                'p95': sorted(values)[int(len(values) * 0.95)] if len(values) > 0 else 0,
                'p99': sorted(values)[int(len(values) * 0.99)] if len(values) > 0 else 0
            }
    
    def get_function_stats(self, function_name: str) -> Optional[Dict]:
        """
        Get function performance statistics
        
        Args:
            function_name: Function name
            
        Returns:
            Statistics dictionary or None
        """
        return self.get_histogram_stats(f"function_duration_{function_name}")
    
    def get_metrics_summary(self, last_minutes: int = 60) -> Dict:
        """
        Get metrics summary for last N minutes
        
        Args:
            last_minutes: Number of minutes to look back
            
        Returns:
            Summary dictionary
        """
        with self.lock:
            cutoff = datetime.now() - timedelta(minutes=last_minutes)
            recent_metrics = [m for m in self.metrics if m.timestamp >= cutoff]
            
            # Group by name
            by_name = defaultdict(list)
            for metric in recent_metrics:
                by_name[metric.name].append(metric.value)
            
            summary = {
                'gauges': dict(self.gauges),
                'counters': dict(self.counters),
                'recent_metrics': {
                    name: {
                        'count': len(values),
                        'avg': sum(values) / len(values) if values else 0,
                        'min': min(values) if values else 0,
                        'max': max(values) if values else 0
                    }
                    for name, values in by_name.items()
                },
                'function_timings': {
                    name: self.get_function_stats(name)
                    for name in self.function_timings.keys()
                }
            }
            
            return summary
    
    def export_prometheus_format(self) -> str:
        """
        Export metrics in Prometheus format
        
        Returns:
            Prometheus format string
        """
        lines = []
        
        with self.lock:
            # Gauges
            for name, value in self.gauges.items():
                lines.append(f"# TYPE {name} gauge")
                lines.append(f"{name} {value}")
            
            # Counters
            for name, value in self.counters.items():
                lines.append(f"# TYPE {name} counter")
                lines.append(f"{name} {value}")
            
            # Histograms
            for name, values in self.histograms.items():
                if values:
                    stats = self.get_histogram_stats(name)
                    if stats:
                        lines.append(f"# TYPE {name} histogram")
                        lines.append(f"{name}_count {stats['count']}")
                        lines.append(f"{name}_sum {sum(values)}")
                        lines.append(f"{name}_mean {stats['mean']}")
                        lines.append(f"{name}_p95 {stats['p95']}")
        
        return "\n".join(lines)
    
    def clear(self):
        """Clear all metrics"""
        with self.lock:
            self.metrics.clear()
            self.counters.clear()
            self.gauges.clear()
            self.histograms.clear()
            self.function_timings.clear()


# Global metrics collector instance
_metrics_collector: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    """Get global metrics collector instance"""
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector


# Decorator for timing functions
def track_timing(func_name: Optional[str] = None):
    """
    Decorator to track function execution time
    
    Usage:
        @track_timing()
        def my_function():
            ...
    """
    def decorator(func):
        name = func_name or f"{func.__module__}.{func.__name__}"
        collector = get_metrics_collector()
        
        def wrapper(*args, **kwargs):
            start = time.time()
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                duration = time.time() - start
                collector.record_timing(name, duration)
        
        return wrapper
    
    return decorator

