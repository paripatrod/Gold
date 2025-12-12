"""
🛡️ ADVANCED RISK MANAGEMENT v2.0
==================================
State-of-the-art Risk Management:

📊 FEATURES:
1. Kelly Criterion - Optimal position sizing
2. Monte Carlo Simulation - Drawdown scenarios
3. Value at Risk (VaR) - Risk exposure
4. Correlation-based Position Sizing
5. Dynamic Stop Loss adjustment
6. Slippage & Gap handling
7. Auto-reconnect functionality

Author: AI Trading Bot
Version: 2.0
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import time
import warnings
warnings.filterwarnings('ignore')

try:
    from scipy import stats
    from scipy.stats import norm
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("⚠️ SciPy not available")


# ==============================================================================
# 1. KELLY CRITERION - OPTIMAL POSITION SIZING
# ==============================================================================

class KellyCriterion:
    """
    🎯 Kelly Criterion for Optimal Position Sizing
    - Mathematically optimal bet sizing
    - Maximizes long-term growth rate
    - Uses fractional Kelly for safety
    """
    
    def __init__(self, fraction: float = 0.25, min_trades: int = 30):
        self.fraction = fraction  # Use fractional Kelly (25% = quarter Kelly)
        self.min_trades = min_trades
        self.trade_history: List[Dict] = []
    
    def add_trade(self, win: bool, profit_pct: float, loss_pct: float = None):
        """Add a trade to history"""
        self.trade_history.append({
            'win': win,
            'profit_pct': profit_pct,
            'loss_pct': loss_pct or profit_pct,
            'timestamp': datetime.now()
        })
        
        # Keep last 100 trades
        if len(self.trade_history) > 100:
            self.trade_history = self.trade_history[-100:]
    
    def calculate_kelly(self) -> Dict:
        """
        Calculate Kelly Criterion
        f* = (bp - q) / b
        where:
        - b = average win / average loss (odds)
        - p = probability of winning
        - q = probability of losing (1 - p)
        """
        if len(self.trade_history) < self.min_trades:
            return {
                'kelly_pct': 1.0,  # Default 1% risk
                'fractional_kelly_pct': 1.0,
                'recommended_risk_pct': 1.0,  # Default risk
                'message': f'Not enough trades ({len(self.trade_history)}/{self.min_trades})'
            }
        
        # Calculate win rate
        wins = [t for t in self.trade_history if t['win']]
        losses = [t for t in self.trade_history if not t['win']]
        
        if len(wins) == 0 or len(losses) == 0:
            return {
                'kelly_pct': 1.0,
                'fractional_kelly_pct': 1.0,
                'recommended_risk_pct': 1.0,
                'message': 'Not enough diversity in trades'
            }
        
        p = len(wins) / len(self.trade_history)  # Win probability
        q = 1 - p  # Loss probability
        
        # Average win and loss
        avg_win = np.mean([t['profit_pct'] for t in wins])
        avg_loss = abs(np.mean([t['loss_pct'] for t in losses]))
        
        if avg_loss == 0:
            avg_loss = 0.01
        
        b = avg_win / avg_loss  # Odds ratio
        
        # Kelly formula: f* = (bp - q) / b
        kelly = (b * p - q) / b
        
        # Fractional Kelly (more conservative)
        fractional_kelly = kelly * self.fraction
        
        # Clamp to reasonable range
        kelly = max(-0.5, min(0.5, kelly))  # -50% to 50%
        fractional_kelly = max(0.01, min(0.1, fractional_kelly))  # 1% to 10%
        
        return {
            'kelly_pct': round(kelly * 100, 2),
            'fractional_kelly_pct': round(fractional_kelly * 100, 2),
            'win_rate': round(p * 100, 1),
            'avg_win_pct': round(avg_win, 2),
            'avg_loss_pct': round(avg_loss, 2),
            'odds_ratio': round(b, 2),
            'sample_size': len(self.trade_history),
            'recommended_risk_pct': round(fractional_kelly * 100, 2)
        }
    
    def get_position_size(self, balance: float, base_lot: float = 0.01) -> float:
        """Get recommended position size based on Kelly"""
        kelly_result = self.calculate_kelly()
        risk_pct = kelly_result['recommended_risk_pct'] / 100
        
        # Simple calculation: adjust lot based on Kelly
        adjusted_lot = base_lot * (1 + risk_pct * 10)  # Scale up/down
        
        return round(max(0.01, min(1.0, adjusted_lot)), 2)


# ==============================================================================
# 2. MONTE CARLO SIMULATION
# ==============================================================================

class MonteCarloSimulator:
    """
    🎲 Monte Carlo Simulation for Risk Analysis
    - Simulate thousands of trading scenarios
    - Calculate probability of drawdown
    - Estimate worst-case scenarios
    """
    
    def __init__(self, num_simulations: int = 10000):
        self.num_simulations = num_simulations
    
    def simulate_equity_curve(self, win_rate: float, avg_win: float, avg_loss: float,
                              num_trades: int, initial_balance: float = 10000) -> Dict:
        """
        Simulate equity curves and calculate risk metrics
        """
        simulations = []
        max_drawdowns = []
        final_balances = []
        
        for _ in range(self.num_simulations):
            balance = initial_balance
            peak = initial_balance
            max_dd = 0
            equity = [initial_balance]
            
            for _ in range(num_trades):
                if np.random.random() < win_rate:
                    balance += balance * avg_win / 100
                else:
                    balance -= balance * avg_loss / 100
                
                equity.append(balance)
                
                if balance > peak:
                    peak = balance
                
                dd = (peak - balance) / peak
                if dd > max_dd:
                    max_dd = dd
            
            simulations.append(equity)
            max_drawdowns.append(max_dd)
            final_balances.append(balance)
        
        # Calculate statistics
        max_drawdowns = np.array(max_drawdowns) * 100
        final_balances = np.array(final_balances)
        
        return {
            'median_final_balance': float(np.median(final_balances)),
            'mean_final_balance': float(np.mean(final_balances)),
            'worst_case_balance': float(np.percentile(final_balances, 5)),
            'best_case_balance': float(np.percentile(final_balances, 95)),
            'median_max_drawdown': float(np.median(max_drawdowns)),
            'mean_max_drawdown': float(np.mean(max_drawdowns)),
            'worst_case_drawdown': float(np.percentile(max_drawdowns, 95)),
            'prob_losing_50pct': float(np.mean(final_balances < initial_balance * 0.5) * 100),
            'prob_doubling': float(np.mean(final_balances > initial_balance * 2) * 100),
            'sharpe_ratio': self._calculate_sharpe(final_balances, initial_balance, num_trades)
        }
    
    def _calculate_sharpe(self, final_balances: np.ndarray, initial: float, num_trades: int) -> float:
        """Calculate Sharpe Ratio from simulations"""
        returns = (final_balances - initial) / initial
        if np.std(returns) == 0:
            return 0
        return float(np.mean(returns) / np.std(returns) * np.sqrt(num_trades))
    
    def calculate_optimal_risk(self, win_rate: float, avg_win: float, avg_loss: float,
                               target_max_dd: float = 20) -> float:
        """
        Find optimal risk per trade to stay within target max drawdown
        """
        test_risks = np.linspace(0.5, 10, 20)  # 0.5% to 10%
        
        for risk in test_risks:
            result = self.simulate_equity_curve(
                win_rate, avg_win * risk, avg_loss * risk,
                num_trades=100, initial_balance=10000
            )
            
            if result['worst_case_drawdown'] > target_max_dd:
                # Return previous risk level
                return float(max(0.5, risk - 0.5))
        
        return float(test_risks[-1])


# ==============================================================================
# 3. VALUE AT RISK (VaR)
# ==============================================================================

class ValueAtRisk:
    """
    📊 Value at Risk Calculator
    - Parametric VaR
    - Historical VaR
    - Monte Carlo VaR
    """
    
    def __init__(self, confidence_level: float = 0.95):
        self.confidence_level = confidence_level
    
    def parametric_var(self, returns: np.ndarray, position_value: float) -> Dict:
        """
        Calculate Parametric VaR (assumes normal distribution)
        """
        if not SCIPY_AVAILABLE:
            return {'var': 0, 'method': 'unavailable'}
        
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        
        # Z-score for confidence level
        z_score = norm.ppf(1 - self.confidence_level)
        
        var_pct = mean_return + z_score * std_return
        var_amount = position_value * abs(var_pct)
        
        # Conditional VaR (Expected Shortfall)
        cvar_pct = mean_return - std_return * norm.pdf(norm.ppf(1 - self.confidence_level)) / (1 - self.confidence_level)
        cvar_amount = position_value * abs(cvar_pct)
        
        return {
            'var_pct': round(abs(var_pct) * 100, 2),
            'var_amount': round(var_amount, 2),
            'cvar_pct': round(abs(cvar_pct) * 100, 2),
            'cvar_amount': round(cvar_amount, 2),
            'method': 'parametric',
            'confidence': self.confidence_level
        }
    
    def historical_var(self, returns: np.ndarray, position_value: float) -> Dict:
        """
        Calculate Historical VaR (non-parametric)
        """
        var_pct = np.percentile(returns, (1 - self.confidence_level) * 100)
        var_amount = position_value * abs(var_pct)
        
        # Historical CVaR
        cvar_pct = np.mean(returns[returns <= var_pct])
        cvar_amount = position_value * abs(cvar_pct)
        
        return {
            'var_pct': round(abs(var_pct) * 100, 2),
            'var_amount': round(var_amount, 2),
            'cvar_pct': round(abs(cvar_pct) * 100, 2),
            'cvar_amount': round(cvar_amount, 2),
            'method': 'historical',
            'confidence': self.confidence_level
        }
    
    def calculate_var(self, df: pd.DataFrame, position_value: float) -> Dict:
        """
        Calculate VaR using multiple methods
        """
        returns = df['close'].pct_change().dropna().values
        
        parametric = self.parametric_var(returns, position_value)
        historical = self.historical_var(returns, position_value)
        
        # Conservative: use the higher VaR
        conservative_var = max(parametric['var_amount'], historical['var_amount'])
        
        return {
            'parametric': parametric,
            'historical': historical,
            'conservative_var': conservative_var,
            'recommendation': f"Max daily loss risk: ${conservative_var:.2f} at {self.confidence_level*100}% confidence"
        }


# ==============================================================================
# 4. CORRELATION-BASED POSITION SIZING
# ==============================================================================

class CorrelationPositionSizer:
    """
    🔗 Correlation-Based Position Sizing
    - Reduce lot if trades are correlated
    - Diversification-aware sizing
    """
    
    def __init__(self, max_correlation: float = 0.5):
        self.max_correlation = max_correlation
        self.open_trades: List[Dict] = []
    
    def add_trade(self, symbol: str, direction: str, entry_price: float, 
                  entry_time: datetime, features: np.ndarray = None):
        """Add a trade for correlation tracking"""
        self.open_trades.append({
            'symbol': symbol,
            'direction': direction,
            'entry_price': entry_price,
            'entry_time': entry_time,
            'features': features
        })
    
    def remove_trade(self, symbol: str):
        """Remove a closed trade"""
        self.open_trades = [t for t in self.open_trades if t['symbol'] != symbol]
    
    def get_correlation_adjustment(self, new_direction: str, new_features: np.ndarray = None) -> float:
        """
        Calculate lot size adjustment based on correlation with existing trades
        Returns multiplier: 1.0 = full size, 0.5 = half size, etc.
        """
        if len(self.open_trades) == 0:
            return 1.0
        
        # Count same-direction trades
        same_direction = sum(1 for t in self.open_trades if t['direction'] == new_direction)
        total_trades = len(self.open_trades)
        
        # More same-direction trades = reduce size
        direction_penalty = 1.0 - (same_direction * 0.15)  # 15% reduction per same-direction trade
        
        # Feature correlation (if available)
        feature_penalty = 1.0
        if new_features is not None:
            correlations = []
            for trade in self.open_trades:
                if trade['features'] is not None:
                    corr = np.corrcoef(new_features.flatten(), trade['features'].flatten())[0, 1]
                    if not np.isnan(corr):
                        correlations.append(abs(corr))
            
            if correlations:
                avg_corr = np.mean(correlations)
                if avg_corr > self.max_correlation:
                    feature_penalty = 1.0 - (avg_corr - self.max_correlation)
        
        # Combine penalties
        adjustment = direction_penalty * feature_penalty
        
        # Clamp to reasonable range
        return max(0.25, min(1.0, adjustment))
    
    def get_recommended_lot(self, base_lot: float, new_direction: str, 
                           new_features: np.ndarray = None) -> Dict:
        """Get recommended lot size with explanation"""
        adjustment = self.get_correlation_adjustment(new_direction, new_features)
        adjusted_lot = round(base_lot * adjustment, 2)
        
        return {
            'base_lot': base_lot,
            'adjusted_lot': adjusted_lot,
            'adjustment_factor': round(adjustment, 2),
            'open_trades': len(self.open_trades),
            'reason': f"Adjusted for {len(self.open_trades)} open trades"
        }


# ==============================================================================
# 5. SLIPPAGE & GAP HANDLER
# ==============================================================================

class SlippageGapHandler:
    """
    📉 Handle Slippage and Market Gaps
    - Add slippage buffer to SL/TP
    - Detect and handle price gaps
    - Adjust orders for volatility
    """
    
    def __init__(self, default_slippage_pips: float = 3.0):
        self.default_slippage = default_slippage_pips
        self.slippage_history: List[float] = []
    
    def record_slippage(self, expected_price: float, actual_price: float):
        """Record actual slippage for adaptive adjustment"""
        slippage = abs(actual_price - expected_price)
        self.slippage_history.append(slippage)
        
        # Keep last 50 records
        if len(self.slippage_history) > 50:
            self.slippage_history = self.slippage_history[-50:]
    
    def get_expected_slippage(self) -> float:
        """Get expected slippage based on history"""
        if len(self.slippage_history) < 5:
            return self.default_slippage
        
        # Use 90th percentile for conservative estimate
        return float(np.percentile(self.slippage_history, 90))
    
    def adjust_sl_for_slippage(self, sl: float, direction: str, 
                                current_price: float, point: float = 0.01) -> float:
        """Adjust SL to account for slippage"""
        slippage = self.get_expected_slippage()
        slippage_value = slippage * point
        
        if direction == "BUY":
            return round(sl - slippage_value, 2)  # Move SL further away
        else:
            return round(sl + slippage_value, 2)
    
    def adjust_tp_for_slippage(self, tp: float, direction: str, 
                                current_price: float, point: float = 0.01) -> float:
        """Adjust TP to account for slippage"""
        slippage = self.get_expected_slippage()
        slippage_value = slippage * point
        
        if direction == "BUY":
            return round(tp - slippage_value, 2)  # Reduce TP target
        else:
            return round(tp + slippage_value, 2)
    
    def detect_gap(self, df: pd.DataFrame, threshold_atr_mult: float = 2.0) -> Dict:
        """Detect if there's a price gap"""
        if len(df) < 2:
            return {'gap_detected': False}
        
        prev_close = df['close'].iloc[-2]
        current_open = df['open'].iloc[-1]
        atr = df['atr'].iloc[-1] if 'atr' in df.columns else abs(prev_close * 0.01)
        
        gap_size = abs(current_open - prev_close)
        gap_atr = gap_size / atr if atr > 0 else 0
        
        is_gap = gap_atr >= threshold_atr_mult
        gap_direction = "UP" if current_open > prev_close else "DOWN"
        
        return {
            'gap_detected': is_gap,
            'gap_size': float(gap_size),
            'gap_atr_mult': float(gap_atr),
            'gap_direction': gap_direction if is_gap else None,
            'recommendation': 'WAIT' if is_gap else 'OK'
        }
    
    def should_skip_entry(self, df: pd.DataFrame) -> Tuple[bool, str]:
        """Check if entry should be skipped due to gap"""
        gap_result = self.detect_gap(df)
        
        if gap_result['gap_detected']:
            return True, f"Gap detected: {gap_result['gap_direction']} ({gap_result['gap_size']:.2f})"
        
        return False, ""


# ==============================================================================
# 6. AUTO-RECONNECT HANDLER
# ==============================================================================

class AutoReconnectHandler:
    """
    🔄 Automatic Reconnection Handler
    - Detect connection loss
    - Auto-reconnect with exponential backoff
    - State recovery after reconnect
    """
    
    def __init__(self, max_retries: int = 10, base_delay: float = 1.0):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.retry_count = 0
        self.last_connection_time = None
        self.is_connected = False
        self.connection_history: List[Dict] = []
    
    def check_connection(self, check_func) -> bool:
        """Check if connection is alive"""
        try:
            result = check_func()
            if result:
                if not self.is_connected:
                    self._log_reconnect()
                self.is_connected = True
                self.retry_count = 0
                self.last_connection_time = datetime.now()
                return True
            else:
                self.is_connected = False
                return False
        except:
            self.is_connected = False
            return False
    
    def reconnect(self, connect_func) -> bool:
        """Attempt to reconnect with exponential backoff"""
        for attempt in range(self.max_retries):
            try:
                # Exponential backoff
                delay = self.base_delay * (2 ** attempt)
                delay = min(delay, 60)  # Max 60 seconds
                
                print(f"🔄 Reconnect attempt {attempt + 1}/{self.max_retries} (waiting {delay:.1f}s)...")
                time.sleep(delay)
                
                result = connect_func()
                if result:
                    self.is_connected = True
                    self.retry_count = 0
                    self.last_connection_time = datetime.now()
                    self._log_reconnect()
                    print("✅ Reconnected successfully!")
                    return True
                    
            except Exception as e:
                print(f"❌ Reconnect attempt {attempt + 1} failed: {e}")
                self.retry_count = attempt + 1
        
        print(f"🛑 Failed to reconnect after {self.max_retries} attempts")
        return False
    
    def _log_reconnect(self):
        """Log reconnection event"""
        self.connection_history.append({
            'time': datetime.now(),
            'event': 'reconnected',
            'attempts': self.retry_count
        })
        
        # Keep last 100 events
        if len(self.connection_history) > 100:
            self.connection_history = self.connection_history[-100:]
    
    def get_uptime(self) -> Optional[timedelta]:
        """Get time since last successful connection"""
        if self.last_connection_time:
            return datetime.now() - self.last_connection_time
        return None
    
    def get_stats(self) -> Dict:
        """Get connection statistics"""
        return {
            'is_connected': self.is_connected,
            'retry_count': self.retry_count,
            'last_connection': self.last_connection_time.isoformat() if self.last_connection_time else None,
            'uptime': str(self.get_uptime()) if self.get_uptime() else None,
            'total_reconnects': len([e for e in self.connection_history if e['event'] == 'reconnected'])
        }


# ==============================================================================
# 7. ADVANCED RISK MANAGER (COMBINED)
# ==============================================================================

class AdvancedRiskManager:
    """
    🛡️ Complete Risk Management System
    Combines all risk management components
    """
    
    def __init__(self, initial_balance: float = 10000, 
                 max_risk_per_trade: float = 2.0,
                 max_daily_loss: float = 5.0,
                 max_drawdown: float = 15.0):
        
        self.initial_balance = initial_balance
        self.max_risk_per_trade = max_risk_per_trade
        self.max_daily_loss = max_daily_loss
        self.max_drawdown = max_drawdown
        
        # Components
        self.kelly = KellyCriterion(fraction=0.25)
        self.monte_carlo = MonteCarloSimulator(num_simulations=5000)
        self.var = ValueAtRisk(confidence_level=0.95)
        self.correlation_sizer = CorrelationPositionSizer()
        self.slippage_handler = SlippageGapHandler()
        self.reconnect_handler = AutoReconnectHandler()
        
        # Tracking
        self.daily_pnl = 0.0
        self.peak_balance = initial_balance
        self.current_balance = initial_balance
    
    def update_balance(self, new_balance: float):
        """Update balance and peak tracking"""
        self.current_balance = new_balance
        if new_balance > self.peak_balance:
            self.peak_balance = new_balance
    
    def get_current_drawdown(self) -> float:
        """Get current drawdown percentage"""
        if self.peak_balance <= 0:
            return 0
        return (self.peak_balance - self.current_balance) / self.peak_balance * 100
    
    def can_trade(self) -> Tuple[bool, str]:
        """Check if trading is allowed based on risk limits"""
        
        # Check drawdown limit
        drawdown = self.get_current_drawdown()
        if drawdown >= self.max_drawdown:
            return False, f"Max drawdown reached: {drawdown:.1f}% >= {self.max_drawdown}%"
        
        # Check daily loss limit
        if self.daily_pnl < 0:
            daily_loss_pct = abs(self.daily_pnl) / self.initial_balance * 100
            if daily_loss_pct >= self.max_daily_loss:
                return False, f"Daily loss limit reached: {daily_loss_pct:.1f}% >= {self.max_daily_loss}%"
        
        # Check minimum balance
        min_balance = self.initial_balance * 0.5  # 50% of initial
        if self.current_balance < min_balance:
            return False, f"Balance too low: ${self.current_balance:.2f} < ${min_balance:.2f}"
        
        return True, "OK"
    
    def calculate_optimal_lot(self, base_lot: float, direction: str, 
                              df: pd.DataFrame = None) -> Dict:
        """Calculate optimal lot size using all methods"""
        
        # 1. Kelly Criterion
        kelly_result = self.kelly.calculate_kelly()
        kelly_multiplier = kelly_result.get('recommended_risk_pct', 1) / 100
        
        # 2. Correlation adjustment
        corr_result = self.correlation_sizer.get_recommended_lot(base_lot, direction)
        corr_factor = corr_result['adjustment_factor']
        
        # 3. Drawdown reduction
        drawdown = self.get_current_drawdown()
        dd_factor = 1.0 - (drawdown / self.max_drawdown * 0.5)  # Reduce up to 50%
        dd_factor = max(0.5, dd_factor)
        
        # 4. VaR consideration
        var_factor = 1.0
        if df is not None:
            var_result = self.var.calculate_var(df, self.current_balance)
            if var_result['conservative_var'] > self.current_balance * 0.05:
                var_factor = 0.8  # Reduce if VaR is high
        
        # Combine factors
        final_factor = min(kelly_multiplier * 10, 1.0) * corr_factor * dd_factor * var_factor
        final_lot = round(base_lot * final_factor, 2)
        final_lot = max(0.01, min(1.0, final_lot))  # Clamp
        
        return {
            'base_lot': base_lot,
            'final_lot': final_lot,
            'kelly_factor': round(kelly_multiplier * 10, 2),
            'correlation_factor': round(corr_factor, 2),
            'drawdown_factor': round(dd_factor, 2),
            'var_factor': round(var_factor, 2),
            'total_adjustment': round(final_factor, 2),
            'kelly_details': kelly_result,
            'correlation_details': corr_result
        }
    
    def adjust_sl_tp(self, sl: float, tp: float, direction: str, 
                     current_price: float, df: pd.DataFrame = None) -> Dict:
        """Adjust SL/TP for slippage and gaps"""
        
        # Check for gaps
        skip_entry = False
        skip_reason = ""
        if df is not None:
            skip_entry, skip_reason = self.slippage_handler.should_skip_entry(df)
        
        # Adjust for slippage
        adjusted_sl = self.slippage_handler.adjust_sl_for_slippage(sl, direction, current_price)
        adjusted_tp = self.slippage_handler.adjust_tp_for_slippage(tp, direction, current_price)
        
        return {
            'original_sl': sl,
            'original_tp': tp,
            'adjusted_sl': adjusted_sl,
            'adjusted_tp': adjusted_tp,
            'slippage_buffer': self.slippage_handler.get_expected_slippage(),
            'skip_entry': skip_entry,
            'skip_reason': skip_reason
        }
    
    def run_risk_simulation(self, win_rate: float, avg_win: float, avg_loss: float) -> Dict:
        """Run Monte Carlo simulation for risk assessment"""
        return self.monte_carlo.simulate_equity_curve(
            win_rate / 100, avg_win, avg_loss, num_trades=100, 
            initial_balance=self.current_balance
        )
    
    def get_risk_summary(self, df: pd.DataFrame = None) -> Dict:
        """Get comprehensive risk summary"""
        can_trade, reason = self.can_trade()
        
        summary = {
            'can_trade': can_trade,
            'trade_blocked_reason': reason if not can_trade else None,
            'current_balance': self.current_balance,
            'peak_balance': self.peak_balance,
            'current_drawdown_pct': round(self.get_current_drawdown(), 2),
            'daily_pnl': self.daily_pnl,
            'max_allowed_drawdown': self.max_drawdown,
            'max_allowed_daily_loss': self.max_daily_loss,
            'kelly': self.kelly.calculate_kelly(),
            'connection': self.reconnect_handler.get_stats()
        }
        
        if df is not None:
            summary['var'] = self.var.calculate_var(df, self.current_balance)
        
        return summary


# ==============================================================================
# 8. PERFORMANCE METRICS
# ==============================================================================

class PerformanceMetrics:
    """
    📊 Advanced Performance Metrics
    - Sharpe Ratio
    - Sortino Ratio
    - Calmar Ratio
    - Max Drawdown Duration
    """
    
    def __init__(self, risk_free_rate: float = 0.02):
        self.risk_free_rate = risk_free_rate / 252  # Daily
    
    def calculate_all(self, returns: np.ndarray, equity_curve: np.ndarray = None) -> Dict:
        """Calculate all performance metrics"""
        
        if len(returns) < 2:
            return {'error': 'Not enough data'}
        
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        
        # Sharpe Ratio
        sharpe = (mean_return - self.risk_free_rate) / (std_return + 1e-10) * np.sqrt(252)
        
        # Sortino Ratio (downside deviation)
        downside_returns = returns[returns < 0]
        downside_std = np.std(downside_returns) if len(downside_returns) > 0 else std_return
        sortino = (mean_return - self.risk_free_rate) / (downside_std + 1e-10) * np.sqrt(252)
        
        # Max Drawdown
        if equity_curve is not None:
            max_dd, max_dd_duration = self._calculate_max_drawdown(equity_curve)
        else:
            cumulative = (1 + returns).cumprod()
            max_dd, max_dd_duration = self._calculate_max_drawdown(cumulative)
        
        # Calmar Ratio (annual return / max drawdown)
        annual_return = (1 + mean_return) ** 252 - 1
        calmar = annual_return / (max_dd + 1e-10)
        
        # Win Rate and other stats
        wins = returns[returns > 0]
        losses = returns[returns < 0]
        win_rate = len(wins) / len(returns) * 100 if len(returns) > 0 else 0
        
        profit_factor = abs(np.sum(wins)) / (abs(np.sum(losses)) + 1e-10) if len(losses) > 0 else 0
        
        return {
            'sharpe_ratio': round(float(sharpe), 2),
            'sortino_ratio': round(float(sortino), 2),
            'calmar_ratio': round(float(calmar), 2),
            'max_drawdown_pct': round(float(max_dd * 100), 2),
            'max_drawdown_duration_days': int(max_dd_duration),
            'win_rate_pct': round(float(win_rate), 1),
            'profit_factor': round(float(profit_factor), 2),
            'annual_return_pct': round(float(annual_return * 100), 2),
            'volatility_pct': round(float(std_return * np.sqrt(252) * 100), 2),
            'avg_daily_return_pct': round(float(mean_return * 100), 4),
            'total_trades': len(returns)
        }
    
    def _calculate_max_drawdown(self, equity_curve: np.ndarray) -> Tuple[float, int]:
        """Calculate max drawdown and duration"""
        peak = equity_curve[0]
        max_dd = 0
        dd_start = 0
        max_dd_duration = 0
        current_dd_duration = 0
        
        for i, value in enumerate(equity_curve):
            if value > peak:
                peak = value
                current_dd_duration = 0
            else:
                dd = (peak - value) / peak
                current_dd_duration += 1
                
                if dd > max_dd:
                    max_dd = dd
                    max_dd_duration = current_dd_duration
        
        return max_dd, max_dd_duration


# ==============================================================================
# MAIN EXPORT
# ==============================================================================

print("✅ Advanced Risk Management v2.0 loaded successfully!")
print(f"   - SciPy: {'✓' if SCIPY_AVAILABLE else '✗'}")
