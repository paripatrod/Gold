"""
Risk Management Module
======================
Risk management functions:
- Spread checking
- Daily loss limit
- Maximum drawdown
- Minimum balance
- Dynamic lot sizing
- Margin requirement checking
"""

import logging
from typing import Tuple, Optional, Dict
import MetaTrader5 as mt5

logger = logging.getLogger(__name__)

# Import dependencies (avoid circular import - use lazy import for config/trade_logger)
try:
    from mt5_connection import get_account_info, get_symbol_info
except ImportError:
    logger.error("Cannot import mt5_connection for risk_manager")
    get_account_info = None
    get_symbol_info = None

# config and trade_logger will be imported lazily via _get_config() and _get_trade_logger()
config = None
trade_logger = None


def _get_config():
    """Get config object"""
    global config
    if config is None:
        try:
            from gold_smc_ai_bot import config
        except ImportError:
            logger.error("Cannot import config from gold_smc_ai_bot")
            return None
    return config


def _get_trade_logger():
    """Get trade_logger object"""
    global trade_logger
    if trade_logger is None:
        try:
            from gold_smc_ai_bot import trade_logger
        except ImportError:
            logger.debug("trade_logger not available")
            return None
    return trade_logger


def check_spread(symbol: str = None, max_spread_points: int = None, use_spread_filter: bool = None) -> Tuple[bool, float]:
    """
    Check if spread is acceptable
    
    Args:
        symbol: Symbol to check (uses config if None)
        max_spread_points: Maximum spread in points (uses config if None)
        use_spread_filter: Whether to use spread filter (uses config if None)
        
    Returns:
        Tuple of (is_ok, spread_value)
    """
    try:
        cfg = _get_config()
        if cfg is None:
            return True, 0.0
        
        symbol = symbol or cfg.symbol
        max_spread_points = max_spread_points if max_spread_points is not None else cfg.max_spread_points
        use_spread_filter = use_spread_filter if use_spread_filter is not None else cfg.use_spread_filter
        
        if not use_spread_filter:
            return True, 0.0
        
        symbol_info = get_symbol_info(symbol) if get_symbol_info else mt5.symbol_info(symbol)
        if symbol_info is None:
            logger.warning(f"Cannot get symbol info for {symbol} in check_spread")
            return False, 0.0
        
        spread = symbol_info.spread
        spread_ok = spread <= max_spread_points
        
        return spread_ok, spread
        
    except Exception as e:
        logger.error(f"Error in check_spread: {e}", exc_info=True)
        return False, 0.0


def check_daily_loss_limit(max_daily_loss_percent: float = None, use_daily_loss_limit: bool = None) -> Tuple[bool, float]:
    """
    Check if daily loss limit is reached
    
    Args:
        max_daily_loss_percent: Maximum daily loss percentage (uses config if None)
        use_daily_loss_limit: Whether to use daily loss limit (uses config if None)
        
    Returns:
        Tuple of (is_ok, loss_percent)
    """
    try:
        cfg = _get_config()
        if cfg is None:
            return True, 0.0
        
        max_daily_loss_percent = max_daily_loss_percent if max_daily_loss_percent is not None else cfg.max_daily_loss_percent
        use_daily_loss_limit = use_daily_loss_limit if use_daily_loss_limit is not None else cfg.use_daily_loss_limit
        
        if not use_daily_loss_limit:
            return True, 0.0
        
        logger_obj = _get_trade_logger()
        if logger_obj is None:
            return True, 0.0
        
        account = get_account_info() if get_account_info else {}
        if not account:
            return True, 0.0
        
        daily_pnl = logger_obj.get_daily_pnl()
        starting_balance = logger_obj.starting_balance
        
        if starting_balance <= 0:
            starting_balance = account.get('balance', 0)
        
        # Include unrealized P/L
        daily_pnl += account.get('profit', 0)
        
        if starting_balance <= 0:
            return True, 0.0
        
        loss_percent = abs(min(0, daily_pnl)) / starting_balance * 100
        
        if loss_percent >= max_daily_loss_percent:
            return False, loss_percent
        
        return True, loss_percent
        
    except Exception as e:
        logger.error(f"Error in check_daily_loss_limit: {e}", exc_info=True)
        return True, 0.0


def check_max_drawdown(max_drawdown_percent: float = None, use_max_drawdown: bool = None) -> Tuple[bool, float]:
    """
    Check if maximum drawdown is reached
    
    Args:
        max_drawdown_percent: Maximum drawdown percentage (uses config if None)
        use_max_drawdown: Whether to use max drawdown check (uses config if None)
        
    Returns:
        Tuple of (is_ok, drawdown_percent)
    """
    try:
        cfg = _get_config()
        if cfg is None:
            return True, 0.0
        
        max_drawdown_percent = max_drawdown_percent if max_drawdown_percent is not None else cfg.max_drawdown_percent
        use_max_drawdown = use_max_drawdown if use_max_drawdown is not None else cfg.use_max_drawdown
        
        if not use_max_drawdown:
            return True, 0.0
        
        logger_obj = _get_trade_logger()
        if logger_obj is None:
            return True, 0.0
        
        account = get_account_info() if get_account_info else {}
        if not account:
            return True, 0.0
        
        starting_balance = logger_obj.starting_balance
        current_equity = account.get('equity', 0)
        
        if starting_balance <= 0:
            return True, 0.0
        
        drawdown_percent = (starting_balance - current_equity) / starting_balance * 100
        
        if drawdown_percent >= max_drawdown_percent:
            return False, drawdown_percent
        
        return True, max(0, drawdown_percent)
        
    except Exception as e:
        logger.error(f"Error in check_max_drawdown: {e}", exc_info=True)
        return True, 0.0


def check_min_balance(min_balance_to_trade: float = None) -> Tuple[bool, float]:
    """
    Check if balance meets minimum requirement
    
    Args:
        min_balance_to_trade: Minimum balance required (uses config if None)
        
    Returns:
        Tuple of (is_ok, balance)
    """
    try:
        cfg = _get_config()
        if cfg is None:
            return False, 0.0
        
        min_balance_to_trade = min_balance_to_trade if min_balance_to_trade is not None else cfg.min_balance_to_trade
        
        account = get_account_info() if get_account_info else {}
        if not account:
            return False, 0.0
        
        balance = account.get('balance', 0)
        
        if balance < min_balance_to_trade:
            return False, balance
        
        return True, balance
        
    except Exception as e:
        logger.error(f"Error in check_min_balance: {e}", exc_info=True)
        return False, 0.0


def can_trade(symbol: str = None) -> Tuple[bool, str]:
    """
    Check if trading is allowed (all risk checks)
    
    Args:
        symbol: Symbol to check (uses config if None)
        
    Returns:
        Tuple of (can_trade, reason)
    """
    try:
        cfg = _get_config()
        if cfg is None:
            return False, "Config not available"
        
        symbol = symbol or cfg.symbol
        
        # Check Balance
        balance_ok, balance = check_min_balance()
        if not balance_ok:
            return False, f"⚠️ Balance too low: ${balance:.2f} (min: ${cfg.min_balance_to_trade})"
        
        # Check Spread
        spread_ok, spread = check_spread(symbol)
        if not spread_ok:
            return False, f"⚠️ Spread too high: {spread:.0f} pts (max: {cfg.max_spread_points})"
        
        # Check Daily Loss
        daily_ok, daily_loss = check_daily_loss_limit()
        if not daily_ok:
            return False, f"🛑 Daily loss limit reached: {daily_loss:.1f}% (max: {cfg.max_daily_loss_percent}%)"
        
        # Check Drawdown
        dd_ok, dd = check_max_drawdown()
        if not dd_ok:
            return False, f"🛑 Max drawdown reached: {dd:.1f}% (max: {cfg.max_drawdown_percent}%)"
        
        return True, "✅ All checks passed"
        
    except Exception as e:
        logger.error(f"Error in can_trade: {e}", exc_info=True)
        return False, f"Error in risk checks: {e}"


def calculate_dynamic_lot_size(sl_pips: float, adx: float = None, atr_z: float = None, 
                               risk_per_trade_percent: float = None, use_dynamic_lot: bool = None,
                               min_lot_size: float = None, max_lot_size: float = None,
                               lot_size: float = None) -> float:
    """
    Calculate dynamic lot size based on risk percentage and trend/volatility
    
    Args:
        sl_pips: Stop loss in pips
        adx: ADX value for trend strength
        atr_z: ATR z-score for volatility
        risk_per_trade_percent: Risk percentage per trade (uses config if None)
        use_dynamic_lot: Whether to use dynamic lot sizing (uses config if None)
        min_lot_size: Minimum lot size (uses config if None)
        max_lot_size: Maximum lot size (uses config if None)
        lot_size: Fixed lot size if not using dynamic (uses config if None)
        
    Returns:
        Calculated lot size
    """
    try:
        cfg = _get_config()
        if cfg is None:
            return 0.01
        
        use_dynamic_lot = use_dynamic_lot if use_dynamic_lot is not None else cfg.use_dynamic_lot
        if not use_dynamic_lot:
            return lot_size if lot_size is not None else cfg.lot_size
        
        account = get_account_info() if get_account_info else {}
        if not account:
            return min_lot_size if min_lot_size is not None else cfg.min_lot_size
        
        balance = account.get('balance', 0)
        risk_per_trade_percent = risk_per_trade_percent if risk_per_trade_percent is not None else cfg.risk_per_trade_percent
        min_lot_size = min_lot_size if min_lot_size is not None else cfg.min_lot_size
        max_lot_size = max_lot_size if max_lot_size is not None else cfg.max_lot_size
        
        # Adaptive risk settings for low balance
        if balance < 20:
            effective_risk_percent = 0.5
            effective_max_lot = 0.02
            use_fixed_lot = True
        elif balance < 50:
            effective_risk_percent = 0.75
            effective_max_lot = 0.03
            use_fixed_lot = False
        else:
            effective_risk_percent = risk_per_trade_percent
            effective_max_lot = max_lot_size
            use_fixed_lot = False
        
        if use_fixed_lot:
            return min_lot_size
        
        if sl_pips <= 0:
            return min_lot_size
        
        # Base lot calculation: Risk = Lot * SL_pips * pip_value
        # For Gold: 1 lot = 100 oz, 1 pip = $0.01/oz, so pip_value = $1 per lot per pip
        # Risk = Lot * SL_pips * $1
        # Lot = Risk / (SL_pips * $1)
        risk_amount = balance * (effective_risk_percent / 100)
        pip_value_per_lot = 1.0  # $1 per lot per pip for Gold
        base_lot = risk_amount / (sl_pips * pip_value_per_lot)
        
        # Trend/Volatility adjustment
        adjustment = 1.0
        if adx is not None:
            # Strong trend (ADX > 25): increase lot by 20%
            if adx > 25:
                adjustment *= 1.2
            # Weak trend (ADX < 20): decrease lot by 20%
            elif adx < 20:
                adjustment *= 0.8
        
        if atr_z is not None:
            # High volatility (ATR z > 1): decrease lot by 15%
            if atr_z > 1:
                adjustment *= 0.85
            # Low volatility (ATR z < -1): increase lot by 15%
            elif atr_z < -1:
                adjustment *= 1.15
        
        adjusted_lot = base_lot * adjustment
        
        # Apply limits
        final_lot = max(min_lot_size, min(adjusted_lot, effective_max_lot))
        
        # Round to 2 decimal places
        final_lot = round(final_lot, 2)
        
        return final_lot
        
    except Exception as e:
        logger.error(f"Error in calculate_dynamic_lot_size: {e}", exc_info=True)
        cfg = _get_config()
        return cfg.min_lot_size if cfg else 0.01


def check_margin_requirement(symbol: str, lot_size: float, order_type: int, 
                             price: float = None, use_twin_trading: bool = False) -> Tuple[bool, float, str]:
    """
    Check if there's sufficient margin for the trade
    
    Args:
        symbol: Symbol to trade
        lot_size: Lot size for single position
        order_type: MT5 order type (BUY or SELL)
        price: Entry price (uses current price if None)
        use_twin_trading: Whether using twin trading (2 positions)
        
    Returns:
        Tuple of (has_sufficient_margin, margin_required, reason)
    """
    try:
        from mt5_connection import get_current_price, ensure_mt5_connected
        
        if not ensure_mt5_connected():
            return False, 0.0, "MT5 not connected"
        
        if price is None:
            bid, ask = get_current_price(symbol)
            price = ask if order_type == mt5.ORDER_TYPE_BUY else bid
            if price == 0.0:
                return False, 0.0, "Cannot get current price"
        
        # Calculate margin per position
        margin_per_position = mt5.order_calc_margin(order_type, symbol, lot_size, price)
        if margin_per_position is None:
            return False, 0.0, "Cannot calculate margin"
        
        # Total margin required
        if use_twin_trading:
            margin_required = margin_per_position * 2
        else:
            margin_required = margin_per_position
        
        # Get free margin
        account = get_account_info() if get_account_info else {}
        if not account:
            return False, margin_required, "Cannot get account info"
        
        free_margin = account.get('free_margin', 0)
        
        # Check if sufficient (need at least 10% buffer)
        if free_margin < margin_required * 1.1:
            reason = f"Insufficient margin: Free=${free_margin:.2f}, Required=${margin_required:.2f}"
            return False, margin_required, reason
        
        return True, margin_required, "Sufficient margin"
        
    except Exception as e:
        logger.error(f"Error in check_margin_requirement: {e}", exc_info=True)
        return False, 0.0, f"Error: {e}"

