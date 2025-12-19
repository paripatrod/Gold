"""
Advanced Analytics Module
=========================
Advanced trade analysis and performance metrics
"""

import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from collections import defaultdict
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class TradingAnalytics:
    """
    Advanced analytics for trading performance
    
    Features:
    - Win rate by time of day
    - Performance by market regime
    - Entry type effectiveness
    - Trade duration analysis
    - Profit distribution
    """
    
    def __init__(self, database=None):
        """
        Initialize analytics
        
        Args:
            database: Database instance (optional)
        """
        self.database = database
    
    def analyze_win_rate_by_hour(self, trades: List[Dict]) -> Dict[int, Dict]:
        """
        Analyze win rate by hour of day
        
        Args:
            trades: List of trade dictionaries
            
        Returns:
            Dictionary of hour -> statistics
        """
        hourly_stats = defaultdict(lambda: {'wins': 0, 'losses': 0, 'total_profit': 0.0})
        
        for trade in trades:
            if not trade.get('entry_time'):
                continue
            
            try:
                entry_time = datetime.fromisoformat(trade['entry_time']) if isinstance(trade['entry_time'], str) else trade['entry_time']
                hour = entry_time.hour
                
                profit = trade.get('profit', 0.0)
                if profit > 0:
                    hourly_stats[hour]['wins'] += 1
                else:
                    hourly_stats[hour]['losses'] += 1
                
                hourly_stats[hour]['total_profit'] += profit
            except Exception as e:
                logger.debug(f"Error analyzing trade by hour: {e}")
                continue
        
        result = {}
        for hour, stats in hourly_stats.items():
            total = stats['wins'] + stats['losses']
            result[hour] = {
                'hour': hour,
                'total_trades': total,
                'wins': stats['wins'],
                'losses': stats['losses'],
                'win_rate': stats['wins'] / total if total > 0 else 0.0,
                'total_profit': stats['total_profit'],
                'avg_profit': stats['total_profit'] / total if total > 0 else 0.0
            }
        
        return result
    
    def analyze_by_market_regime(self, trades: List[Dict]) -> Dict[str, Dict]:
        """
        Analyze performance by market regime
        
        Args:
            trades: List of trade dictionaries
            
        Returns:
            Dictionary of regime -> statistics
        """
        regime_stats = defaultdict(lambda: {'wins': 0, 'losses': 0, 'total_profit': 0.0})
        
        for trade in trades:
            regime = trade.get('regime', 'UNKNOWN')
            profit = trade.get('profit', 0.0)
            
            if profit > 0:
                regime_stats[regime]['wins'] += 1
            else:
                regime_stats[regime]['losses'] += 1
            
            regime_stats[regime]['total_profit'] += profit
        
        result = {}
        for regime, stats in regime_stats.items():
            total = stats['wins'] + stats['losses']
            result[regime] = {
                'regime': regime,
                'total_trades': total,
                'wins': stats['wins'],
                'losses': stats['losses'],
                'win_rate': stats['wins'] / total if total > 0 else 0.0,
                'total_profit': stats['total_profit'],
                'avg_profit': stats['total_profit'] / total if total > 0 else 0.0
            }
        
        return result
    
    def analyze_entry_type_effectiveness(self, trades: List[Dict]) -> Dict[str, Dict]:
        """
        Analyze effectiveness of different entry types
        
        Args:
            trades: List of trade dictionaries
            
        Returns:
            Dictionary of entry_type -> statistics
        """
        entry_type_stats = defaultdict(lambda: {'wins': 0, 'losses': 0, 'total_profit': 0.0, 'total_quality': 0, 'count': 0})
        
        for trade in trades:
            entry_type = trade.get('entry_type', 'UNKNOWN')
            profit = trade.get('profit', 0.0)
            quality = trade.get('quality_score', 0)
            
            if profit > 0:
                entry_type_stats[entry_type]['wins'] += 1
            else:
                entry_type_stats[entry_type]['losses'] += 1
            
            entry_type_stats[entry_type]['total_profit'] += profit
            entry_type_stats[entry_type]['total_quality'] += quality
            entry_type_stats[entry_type]['count'] += 1
        
        result = {}
        for entry_type, stats in entry_type_stats.items():
            total = stats['wins'] + stats['losses']
            result[entry_type] = {
                'entry_type': entry_type,
                'total_trades': total,
                'wins': stats['wins'],
                'losses': stats['losses'],
                'win_rate': stats['wins'] / total if total > 0 else 0.0,
                'total_profit': stats['total_profit'],
                'avg_profit': stats['total_profit'] / total if total > 0 else 0.0,
                'avg_quality': stats['total_quality'] / stats['count'] if stats['count'] > 0 else 0.0
            }
        
        return result
    
    def analyze_trade_duration(self, trades: List[Dict]) -> Dict:
        """
        Analyze trade duration statistics
        
        Args:
            trades: List of trade dictionaries
            
        Returns:
            Duration statistics dictionary
        """
        durations = []
        
        for trade in trades:
            entry_time = trade.get('entry_time')
            exit_time = trade.get('exit_time')
            
            if not entry_time or not exit_time:
                continue
            
            try:
                if isinstance(entry_time, str):
                    entry_time = datetime.fromisoformat(entry_time)
                if isinstance(exit_time, str):
                    exit_time = datetime.fromisoformat(exit_time)
                
                duration = (exit_time - entry_time).total_seconds() / 3600  # Hours
                durations.append(duration)
            except Exception as e:
                logger.debug(f"Error calculating trade duration: {e}")
                continue
        
        if not durations:
            return {
                'count': 0,
                'avg_hours': 0.0,
                'min_hours': 0.0,
                'max_hours': 0.0,
                'median_hours': 0.0
            }
        
        return {
            'count': len(durations),
            'avg_hours': np.mean(durations),
            'min_hours': np.min(durations),
            'max_hours': np.max(durations),
            'median_hours': np.median(durations),
            'p25_hours': np.percentile(durations, 25),
            'p75_hours': np.percentile(durations, 75)
        }
    
    def analyze_profit_distribution(self, trades: List[Dict]) -> Dict:
        """
        Analyze profit distribution
        
        Args:
            trades: List of trade dictionaries
            
        Returns:
            Profit distribution statistics
        """
        profits = [trade.get('profit', 0.0) for trade in trades if trade.get('profit') is not None]
        
        if not profits:
            return {
                'count': 0,
                'mean': 0.0,
                'std': 0.0,
                'min': 0.0,
                'max': 0.0,
                'median': 0.0
            }
        
        return {
            'count': len(profits),
            'mean': np.mean(profits),
            'std': np.std(profits),
            'min': np.min(profits),
            'max': np.max(profits),
            'median': np.median(profits),
            'p25': np.percentile(profits, 25),
            'p75': np.percentile(profits, 75),
            'winning_trades': len([p for p in profits if p > 0]),
            'losing_trades': len([p for p in profits if p <= 0]),
            'largest_win': max(profits),
            'largest_loss': min(profits)
        }
    
    def analyze_ai_accuracy_by_confidence(self, predictions: List[Dict]) -> Dict:
        """
        Analyze AI accuracy by confidence level
        
        Args:
            predictions: List of prediction dictionaries
            
        Returns:
            Accuracy by confidence level
        """
        confidence_buckets = defaultdict(lambda: {'correct': 0, 'total': 0})
        
        for pred in predictions:
            confidence = pred.get('confidence', 0.0)
            was_correct = pred.get('was_correct')
            
            if was_correct is None:
                continue
            
            # Bucket confidence (0-0.5, 0.5-0.7, 0.7-0.85, 0.85-1.0)
            if confidence < 0.5:
                bucket = "0.0-0.5"
            elif confidence < 0.7:
                bucket = "0.5-0.7"
            elif confidence < 0.85:
                bucket = "0.7-0.85"
            else:
                bucket = "0.85-1.0"
            
            confidence_buckets[bucket]['total'] += 1
            if was_correct:
                confidence_buckets[bucket]['correct'] += 1
        
        result = {}
        for bucket, stats in confidence_buckets.items():
            result[bucket] = {
                'confidence_range': bucket,
                'total_predictions': stats['total'],
                'correct': stats['correct'],
                'accuracy': stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0
            }
        
        return result
    
    def generate_performance_report(self, trades: List[Dict], predictions: Optional[List[Dict]] = None) -> Dict:
        """
        Generate comprehensive performance report
        
        Args:
            trades: List of trade dictionaries
            predictions: Optional list of prediction dictionaries
            
        Returns:
            Comprehensive performance report
        """
        report = {
            'summary': self._calculate_summary_stats(trades),
            'by_hour': self.analyze_win_rate_by_hour(trades),
            'by_regime': self.analyze_by_market_regime(trades),
            'by_entry_type': self.analyze_entry_type_effectiveness(trades),
            'duration': self.analyze_trade_duration(trades),
            'profit_distribution': self.analyze_profit_distribution(trades),
            'generated_at': datetime.now().isoformat()
        }
        
        if predictions:
            report['ai_accuracy'] = self.analyze_ai_accuracy_by_confidence(predictions)
        
        return report
    
    def _calculate_summary_stats(self, trades: List[Dict]) -> Dict:
        """Calculate summary statistics"""
        if not trades:
            return {
                'total_trades': 0,
                'win_rate': 0.0,
                'total_profit': 0.0
            }
        
        winning = [t for t in trades if t.get('profit', 0) > 0]
        losing = [t for t in trades if t.get('profit', 0) <= 0]
        total_profit = sum(t.get('profit', 0) for t in trades)
        
        return {
            'total_trades': len(trades),
            'winning_trades': len(winning),
            'losing_trades': len(losing),
            'win_rate': len(winning) / len(trades) if trades else 0.0,
            'total_profit': total_profit,
            'avg_profit': total_profit / len(trades) if trades else 0.0,
            'profit_factor': abs(sum(t.get('profit', 0) for t in winning)) / abs(sum(t.get('profit', 0) for t in losing)) if losing else float('inf')
        }


# Global analytics instance
_analytics: Optional[TradingAnalytics] = None


def get_analytics(database=None) -> TradingAnalytics:
    """Get global analytics instance"""
    global _analytics
    if _analytics is None:
        _analytics = TradingAnalytics(database)
    return _analytics

