"""
Position Management Module
===========================
Improved position management with:
- Dynamic SL/TP based on ATR percentile
- ATR-based trailing stop
- Structure-based breakeven
- Partial profit taking
- Multiple trailing levels
- Momentum-based trailing
- Time-based trailing
"""

import logging
from typing import Dict, Optional, Tuple, List
from datetime import datetime, timedelta
import MetaTrader5 as mt5
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Lazy imports
def _get_config():
    try:
        from gold_smc_ai_bot import config
        return config
    except ImportError:
        return None

def _get_candles():
    try:
        from gold_smc_ai_bot import get_candles
        return get_candles
    except ImportError:
        return None

def _get_calculate_indicators():
    try:
        from gold_smc_ai_bot import calculate_indicators
        return calculate_indicators
    except ImportError:
        return None

def _get_smc_indicators():
    try:
        from smc_indicators import find_swing_points, get_sr_levels
        return {
            'find_swing_points': find_swing_points,
            'get_sr_levels': get_sr_levels
        }
    except ImportError:
        return None


def calculate_dynamic_sl_tp(df: pd.DataFrame, direction: str, entry_price: float,
                           market_regime: str = "RANGING") -> Tuple[float, float]:
    """
    Calculate dynamic SL/TP using ATR percentile and market regime
    
    Args:
        df: DataFrame with OHLCV and indicators
        direction: "BUY" or "SELL"
        entry_price: Entry price
        market_regime: "TRENDING" or "RANGING"
        
    Returns:
        Tuple of (sl, tp)
    """
    try:
        if 'atr' not in df.columns or len(df) < 50:
            # Fallback to simple calculation
            current_atr = df['close'].iloc[-1] * 0.01 if len(df) > 0 else 1.0
            if direction == "BUY":
                sl = entry_price - (current_atr * 1.0)
                tp = entry_price + (current_atr * 1.5)
            else:
                sl = entry_price + (current_atr * 1.0)
                tp = entry_price - (current_atr * 1.5)
            return sl, tp
        
        current_atr = df['atr'].iloc[-1]
        current_close = df['close'].iloc[-1]
        
        # Calculate ATR percentile (last 50 periods)
        atr_history = df['atr'].tail(50).values
        atr_percentiles = {
            'p25': np.percentile(atr_history, 25),
            'p50': np.percentile(atr_history, 50),
            'p75': np.percentile(atr_history, 75),
            'p90': np.percentile(atr_history, 90)
        }
        
        # Determine ATR multiplier based on percentile
        if current_atr >= atr_percentiles['p90']:
            atr_multiplier = 2.0  # Very high volatility
        elif current_atr >= atr_percentiles['p75']:
            atr_multiplier = 1.5  # High volatility
        elif current_atr >= atr_percentiles['p50']:
            atr_multiplier = 1.2  # Moderate volatility
        else:
            atr_multiplier = 1.0  # Normal volatility
        
        # Adjust for market regime
        if market_regime == "TRENDING":
            # Trending markets: wider SL/TP
            sl_multiplier = 1.2 * atr_multiplier
            tp_multiplier = 2.0 * atr_multiplier  # Higher R:R in trends
        else:
            # Ranging markets: tighter SL/TP
            sl_multiplier = 0.8 * atr_multiplier
            tp_multiplier = 1.2 * atr_multiplier
        
        # Get swing points and S/R levels
        smc_funcs = _get_smc_indicators()
        swing_high, swing_low = None, None
        sr_levels = {}
        
        if smc_funcs:
            swing_high, swing_low = smc_funcs['find_swing_points'](df)
            sr_levels = smc_funcs['get_sr_levels'](df)
        
        # Calculate SL
        if direction == "BUY":
            # Use swing low if available and reasonable
            if swing_low and swing_low < entry_price:
                sl_dist = entry_price - swing_low
                max_sl_dist = current_atr * (1.5 * sl_multiplier)
                min_sl_dist = current_atr * (0.5 * sl_multiplier)
                
                if min_sl_dist <= sl_dist <= max_sl_dist:
                    sl = swing_low - (current_atr * 0.1)  # Slightly below swing
                elif sl_dist > max_sl_dist:
                    sl = entry_price - (current_atr * sl_multiplier)  # Cap at max
                else:
                    sl = entry_price - (current_atr * sl_multiplier)  # Min distance
            else:
                sl = entry_price - (current_atr * sl_multiplier)
            
            # Calculate TP
            risk_dist = entry_price - sl
            tp = entry_price + (risk_dist * tp_multiplier)
            
            # Check S/R levels for better TP
            if sr_levels.get('r1') and sr_levels['r1'] > entry_price:
                dist_to_r1 = sr_levels['r1'] - entry_price
                min_tp_dist = risk_dist * 1.2  # Minimum 1.2:1 R:R
                if dist_to_r1 >= min_tp_dist:
                    tp = sr_levels['r1'] - (current_atr * 0.1)
        
        else:  # SELL
            # Use swing high if available and reasonable
            if swing_high and swing_high > entry_price:
                sl_dist = swing_high - entry_price
                max_sl_dist = current_atr * (1.5 * sl_multiplier)
                min_sl_dist = current_atr * (0.5 * sl_multiplier)
                
                if min_sl_dist <= sl_dist <= max_sl_dist:
                    sl = swing_high + (current_atr * 0.1)  # Slightly above swing
                elif sl_dist > max_sl_dist:
                    sl = entry_price + (current_atr * sl_multiplier)  # Cap at max
                else:
                    sl = entry_price + (current_atr * sl_multiplier)  # Min distance
            else:
                sl = entry_price + (current_atr * sl_multiplier)
            
            # Calculate TP
            risk_dist = sl - entry_price
            tp = entry_price - (risk_dist * tp_multiplier)
            
            # Check S/R levels for better TP
            if sr_levels.get('s1') and sr_levels['s1'] < entry_price:
                dist_to_s1 = entry_price - sr_levels['s1']
                min_tp_dist = risk_dist * 1.2  # Minimum 1.2:1 R:R
                if dist_to_s1 >= min_tp_dist:
                    tp = sr_levels['s1'] + (current_atr * 0.1)
        
        return sl, tp
        
    except Exception as e:
        logger.error(f"Error calculating dynamic SL/TP: {e}", exc_info=True)
        # Fallback
        current_atr = df['atr'].iloc[-1] if 'atr' in df.columns and len(df) > 0 else 1.0
        if direction == "BUY":
            return entry_price - (current_atr * 1.0), entry_price + (current_atr * 1.5)
        else:
            return entry_price + (current_atr * 1.0), entry_price - (current_atr * 1.5)


def manage_trailing_stop_improved(symbol: str):
    """
    Improved trailing stop with multiple levels, partial profit, momentum, time, and structure
    
    Features:
    - Multiple trailing levels (1R, 2R, 3R+)
    - Partial profit taking
    - Momentum-based trailing
    - Time-based trailing
    - Enhanced structure-based trailing
    """
    try:
        cfg = _get_config()
        if cfg is None or not cfg.use_trailing_stop:
            return
        
        from mt5_connection import get_positions
        positions = get_positions(symbol)
        
        if not positions:
            return
        
        # Get current market data
        get_candles_func = _get_candles()
        calculate_indicators_func = _get_calculate_indicators()
        
        if not get_candles_func or not calculate_indicators_func:
            # Fallback to original trailing stop
            from gold_smc_ai_bot import manage_trailing_stop
            manage_trailing_stop()
            return
        
        df = get_candles_func(symbol, cfg.timeframe, 100)
        if df is None or len(df) < 50:
            return
        
        df = calculate_indicators_func(df)
        if 'atr' not in df.columns:
            return
        
        current_atr = df['atr'].iloc[-1]
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            return
        
        point = symbol_info.point
        tick = mt5.symbol_info_tick(symbol)
        if not tick:
            return
        
        for pos in positions:
            try:
                current_price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
                
                # Check Position Type from comment
                is_twin_trailing = "Twin-Trailing" in pos.comment
                is_twin_fixed = "Twin-Fixed" in pos.comment
                is_standard = "Standard" in pos.comment
                is_runner = "Runner" in pos.comment  # Legacy support
                
                # Twin-Fixed: ไม่ trailing (SL คงที่)
                if is_twin_fixed:
                    continue  # Skip trailing for fixed positions
                
                # Calculate initial risk (R)
                if pos.type == mt5.ORDER_TYPE_BUY:
                    initial_risk = pos.price_open - pos.sl if pos.sl > 0 else current_atr
                    profit_pips = (current_price - pos.price_open) / point
                    profit_r = (current_price - pos.price_open) / initial_risk if initial_risk > 0 else 0
                else:  # SELL
                    initial_risk = pos.sl - pos.price_open if pos.sl > 0 else current_atr
                    profit_pips = (pos.price_open - current_price) / point
                    profit_r = (pos.price_open - current_price) / initial_risk if initial_risk > 0 else 0
                
                # Partial Profit Taking (skip for Twin-Fixed)
                if cfg.use_partial_profit and not is_runner and not is_twin_fixed:
                    if profit_r >= 3.0 and not _partial_profit_manager.has_partial_close(pos.ticket, '3r'):
                        if execute_partial_profit(pos.ticket, pos, cfg.partial_profit_3r, symbol, point):
                            _partial_profit_manager.mark_partial_close(pos.ticket, '3r')
                    elif profit_r >= 2.0 and not _partial_profit_manager.has_partial_close(pos.ticket, '2r'):
                        if execute_partial_profit(pos.ticket, pos, cfg.partial_profit_2r, symbol, point):
                            _partial_profit_manager.mark_partial_close(pos.ticket, '2r')
                    elif profit_r >= 1.0 and not _partial_profit_manager.has_partial_close(pos.ticket, '1r'):
                        if execute_partial_profit(pos.ticket, pos, cfg.partial_profit_1r, symbol, point):
                            _partial_profit_manager.mark_partial_close(pos.ticket, '1r')
                
                # Runner: Breakeven only (Legacy support)
                if is_runner:
                    if pos.type == mt5.ORDER_TYPE_BUY:
                        if profit_pips >= 30 and pos.sl < pos.price_open:
                            new_sl = pos.price_open + (5 * point)
                            modify_sl(pos.ticket, new_sl, pos.tp)
                            logger.info(f"🏃 Runner secured at Breakeven! (Ticket: {pos.ticket})")
                    else:  # SELL
                        if profit_pips >= 30 and (pos.sl > pos.price_open or pos.sl == 0):
                            new_sl = pos.price_open - (5 * point)
                            modify_sl(pos.ticket, new_sl, pos.tp)
                            logger.info(f"🏃 Runner secured at Breakeven! (Ticket: {pos.ticket})")
                    continue
                
                # Standard: Aggressive trailing + Breakeven + Profit Protection
                if is_standard and cfg.standard_aggressive_trailing:
                    # ===== BREAKEVEN PROTECTION =====
                    # ย้าย SL ไปที่ breakeven เมื่อถึง 1R (หรือ 30 pips)
                    if pos.type == mt5.ORDER_TYPE_BUY:
                        # Breakeven: ย้าย SL ไปที่ entry price + offset เมื่อถึง 1R
                        if profit_r >= 1.0 and pos.sl < pos.price_open:
                            breakeven_sl = pos.price_open + (5 * point)  # +5 pips offset
                            if breakeven_sl > pos.sl:
                                modify_sl(pos.ticket, breakeven_sl, pos.tp)
                                logger.info(f"🛡️ Standard Breakeven: SL moved to {breakeven_sl:.2f} (Ticket: {pos.ticket})")
                                continue
                        # Profit Protection: Secure profit ที่ 1R, 2R, 3R
                        elif profit_r >= 3.0:
                            # 3R+: ย้าย SL ไปที่ 2R level
                            secure_sl = pos.price_open + (initial_risk * 2.0)
                            if secure_sl > pos.sl:
                                modify_sl(pos.ticket, secure_sl, pos.tp)
                                logger.info(f"💰 Standard Profit Protection (3R+): SL at 2R = {secure_sl:.2f} (Ticket: {pos.ticket})")
                                continue
                        elif profit_r >= 2.0:
                            # 2R+: ย้าย SL ไปที่ 1R level
                            secure_sl = pos.price_open + (initial_risk * 1.0)
                            if secure_sl > pos.sl:
                                modify_sl(pos.ticket, secure_sl, pos.tp)
                                logger.info(f"💰 Standard Profit Protection (2R+): SL at 1R = {secure_sl:.2f} (Ticket: {pos.ticket})")
                                continue
                        elif profit_r >= 1.0:
                            # 1R+: ย้าย SL ไปที่ breakeven
                            breakeven_sl = pos.price_open + (5 * point)
                            if breakeven_sl > pos.sl:
                                modify_sl(pos.ticket, breakeven_sl, pos.tp)
                                logger.info(f"🛡️ Standard Breakeven (1R+): SL at {breakeven_sl:.2f} (Ticket: {pos.ticket})")
                                continue
                        
                        # Structure-based trailing (ถ้ามี structure level ที่ดีกว่า)
                        structure_target = get_enhanced_structure_targets(
                            df, pos.type, pos.price_open, current_price, current_atr
                        )
                        if structure_target and structure_target > pos.sl and structure_target < current_price:
                            if profit_pips >= 20:
                                modify_sl(pos.ticket, structure_target, pos.tp)
                                logger.info(f"📊 Standard Structure-based SL: {structure_target:.2f} (Ticket: {pos.ticket})")
                                continue
                        
                        # Aggressive trailing: เร็วกว่า, step น้อยกว่า
                        trailing_dist = cfg.standard_trailing_pips * point
                        new_sl = current_price - trailing_dist
                        if profit_pips >= cfg.standard_trailing_start_pips and new_sl > pos.sl:
                            # Check step requirement
                            sl_change = new_sl - pos.sl
                            step_required = cfg.standard_trailing_step_pips * point
                            if sl_change >= step_required:
                                modify_sl(pos.ticket, new_sl, pos.tp)
                                logger.debug(f"📈 Standard Aggressive Trailing SL: {new_sl:.2f} (Ticket: {pos.ticket})")
                    else:  # SELL
                        # Breakeven: ย้าย SL ไปที่ entry price - offset เมื่อถึง 1R
                        if profit_r >= 1.0 and (pos.sl > pos.price_open or pos.sl == 0):
                            breakeven_sl = pos.price_open - (5 * point)  # -5 pips offset
                            if breakeven_sl < pos.sl or pos.sl == 0:
                                modify_sl(pos.ticket, breakeven_sl, pos.tp)
                                logger.info(f"🛡️ Standard Breakeven: SL moved to {breakeven_sl:.2f} (Ticket: {pos.ticket})")
                                continue
                        # Profit Protection: Secure profit ที่ 1R, 2R, 3R
                        elif profit_r >= 3.0:
                            # 3R+: ย้าย SL ไปที่ 2R level
                            secure_sl = pos.price_open - (initial_risk * 2.0)
                            if secure_sl < pos.sl:
                                modify_sl(pos.ticket, secure_sl, pos.tp)
                                logger.info(f"💰 Standard Profit Protection (3R+): SL at 2R = {secure_sl:.2f} (Ticket: {pos.ticket})")
                                continue
                        elif profit_r >= 2.0:
                            # 2R+: ย้าย SL ไปที่ 1R level
                            secure_sl = pos.price_open - (initial_risk * 1.0)
                            if secure_sl < pos.sl:
                                modify_sl(pos.ticket, secure_sl, pos.tp)
                                logger.info(f"💰 Standard Profit Protection (2R+): SL at 1R = {secure_sl:.2f} (Ticket: {pos.ticket})")
                                continue
                        elif profit_r >= 1.0:
                            # 1R+: ย้าย SL ไปที่ breakeven
                            breakeven_sl = pos.price_open - (5 * point)
                            if breakeven_sl < pos.sl or pos.sl == 0:
                                modify_sl(pos.ticket, breakeven_sl, pos.tp)
                                logger.info(f"🛡️ Standard Breakeven (1R+): SL at {breakeven_sl:.2f} (Ticket: {pos.ticket})")
                                continue
                        
                        # Structure-based trailing (ถ้ามี structure level ที่ดีกว่า)
                        structure_target = get_enhanced_structure_targets(
                            df, pos.type, pos.price_open, current_price, current_atr
                        )
                        if structure_target and structure_target < pos.sl and structure_target > current_price:
                            if profit_pips >= 20:
                                modify_sl(pos.ticket, structure_target, pos.tp)
                                logger.info(f"📊 Standard Structure-based SL: {structure_target:.2f} (Ticket: {pos.ticket})")
                                continue
                        
                        # Aggressive trailing: เร็วกว่า, step น้อยกว่า
                        trailing_dist = cfg.standard_trailing_pips * point
                        new_sl = current_price + trailing_dist
                        if profit_pips >= cfg.standard_trailing_start_pips and new_sl < pos.sl:
                            sl_change = pos.sl - new_sl
                            step_required = cfg.standard_trailing_step_pips * point
                            if sl_change >= step_required:
                                modify_sl(pos.ticket, new_sl, pos.tp)
                                logger.debug(f"📈 Standard Aggressive Trailing SL: {new_sl:.2f} (Ticket: {pos.ticket})")
                    continue
                
                # Twin-Trailing / Scalper: Enhanced trailing + Breakeven + Profit Protection
                if pos.type == mt5.ORDER_TYPE_BUY:
                    # ===== BREAKEVEN PROTECTION =====
                    # ย้าย SL ไปที่ breakeven เมื่อถึง 1R
                    if profit_r >= 1.0 and pos.sl < pos.price_open:
                        breakeven_sl = pos.price_open + (5 * point)  # +5 pips offset
                        if breakeven_sl > pos.sl:
                            modify_sl(pos.ticket, breakeven_sl, pos.tp)
                            logger.info(f"🛡️ Twin-Trailing Breakeven: SL moved to {breakeven_sl:.2f} (Ticket: {pos.ticket})")
                            continue
                    
                    # ===== PROFIT PROTECTION =====
                    # Secure profit ที่ 1R, 2R, 3R
                    if profit_r >= 3.0:
                        # 3R+: ย้าย SL ไปที่ 2R level
                        secure_sl = pos.price_open + (initial_risk * 2.0)
                        if secure_sl > pos.sl:
                            modify_sl(pos.ticket, secure_sl, pos.tp)
                            logger.info(f"💰 Twin-Trailing Profit Protection (3R+): SL at 2R = {secure_sl:.2f} (Ticket: {pos.ticket})")
                            continue
                    elif profit_r >= 2.0:
                        # 2R+: ย้าย SL ไปที่ 1R level
                        secure_sl = pos.price_open + (initial_risk * 1.0)
                        if secure_sl > pos.sl:
                            modify_sl(pos.ticket, secure_sl, pos.tp)
                            logger.info(f"💰 Twin-Trailing Profit Protection (2R+): SL at 1R = {secure_sl:.2f} (Ticket: {pos.ticket})")
                            continue
                    elif profit_r >= 1.0:
                        # 1R+: ย้าย SL ไปที่ breakeven
                        breakeven_sl = pos.price_open + (5 * point)
                        if breakeven_sl > pos.sl:
                            modify_sl(pos.ticket, breakeven_sl, pos.tp)
                            logger.info(f"🛡️ Twin-Trailing Breakeven (1R+): SL at {breakeven_sl:.2f} (Ticket: {pos.ticket})")
                            continue
                    
                    # Check enhanced structure-based trailing
                    structure_target = get_enhanced_structure_targets(
                        df, pos.type, pos.price_open, current_price, current_atr
                    )
                    if structure_target and structure_target > pos.sl and structure_target < current_price:
                        if profit_pips >= 20:
                            modify_sl(pos.ticket, structure_target, pos.tp)
                            logger.info(f"📊 Twin-Trailing Structure-based SL: {structure_target:.2f} (Ticket: {pos.ticket})")
                            continue
                    
                    # Calculate trailing distance with multiple factors
                    base_trailing = calculate_trailing_levels(profit_r, current_atr, cfg)
                    momentum_trailing = calculate_momentum_trailing(
                        df, current_price, pos.price_open, "BUY", current_atr, cfg
                    )
                    time_trailing = calculate_time_trailing(pos.time, current_atr, cfg)
                    
                    # Use the tightest trailing (most conservative)
                    atr_trailing_dist = min(base_trailing, momentum_trailing, time_trailing)
                    atr_trailing_step = current_atr * 0.2
                    
                    # Apply trailing
                    new_sl = current_price - atr_trailing_dist
                    if profit_pips >= (atr_trailing_dist / point) and new_sl > pos.sl:
                        if (new_sl - pos.sl) >= atr_trailing_step:
                            modify_sl(pos.ticket, new_sl, pos.tp)
                            logger.debug(f"📈 Twin-Trailing Enhanced Trailing SL: {new_sl:.2f} (Ticket: {pos.ticket}, R: {profit_r:.2f})")
                
                else:  # SELL
                    # ===== BREAKEVEN PROTECTION =====
                    # ย้าย SL ไปที่ breakeven เมื่อถึง 1R
                    if profit_r >= 1.0 and (pos.sl > pos.price_open or pos.sl == 0):
                        breakeven_sl = pos.price_open - (5 * point)  # -5 pips offset
                        if breakeven_sl < pos.sl or pos.sl == 0:
                            modify_sl(pos.ticket, breakeven_sl, pos.tp)
                            logger.info(f"🛡️ Twin-Trailing Breakeven: SL moved to {breakeven_sl:.2f} (Ticket: {pos.ticket})")
                            continue
                    
                    # ===== PROFIT PROTECTION =====
                    # Secure profit ที่ 1R, 2R, 3R
                    if profit_r >= 3.0:
                        # 3R+: ย้าย SL ไปที่ 2R level
                        secure_sl = pos.price_open - (initial_risk * 2.0)
                        if secure_sl < pos.sl:
                            modify_sl(pos.ticket, secure_sl, pos.tp)
                            logger.info(f"💰 Twin-Trailing Profit Protection (3R+): SL at 2R = {secure_sl:.2f} (Ticket: {pos.ticket})")
                            continue
                    elif profit_r >= 2.0:
                        # 2R+: ย้าย SL ไปที่ 1R level
                        secure_sl = pos.price_open - (initial_risk * 1.0)
                        if secure_sl < pos.sl:
                            modify_sl(pos.ticket, secure_sl, pos.tp)
                            logger.info(f"💰 Twin-Trailing Profit Protection (2R+): SL at 1R = {secure_sl:.2f} (Ticket: {pos.ticket})")
                            continue
                    elif profit_r >= 1.0:
                        # 1R+: ย้าย SL ไปที่ breakeven
                        breakeven_sl = pos.price_open - (5 * point)
                        if breakeven_sl < pos.sl or pos.sl == 0:
                            modify_sl(pos.ticket, breakeven_sl, pos.tp)
                            logger.info(f"🛡️ Twin-Trailing Breakeven (1R+): SL at {breakeven_sl:.2f} (Ticket: {pos.ticket})")
                            continue
                    
                    # Check enhanced structure-based trailing
                    structure_target = get_enhanced_structure_targets(
                        df, pos.type, pos.price_open, current_price, current_atr
                    )
                    if structure_target and structure_target < pos.sl and structure_target > current_price:
                        if profit_pips >= 20:
                            modify_sl(pos.ticket, structure_target, pos.tp)
                            logger.info(f"📊 Twin-Trailing Structure-based SL: {structure_target:.2f} (Ticket: {pos.ticket})")
                            continue
                    
                    # Calculate trailing distance with multiple factors
                    base_trailing = calculate_trailing_levels(profit_r, current_atr, cfg)
                    momentum_trailing = calculate_momentum_trailing(
                        df, current_price, pos.price_open, "SELL", current_atr, cfg
                    )
                    time_trailing = calculate_time_trailing(pos.time, current_atr, cfg)
                    
                    # Use the tightest trailing (most conservative)
                    atr_trailing_dist = min(base_trailing, momentum_trailing, time_trailing)
                    atr_trailing_step = current_atr * 0.2
                    
                    # Apply trailing
                    new_sl = current_price + atr_trailing_dist
                    if profit_pips >= (atr_trailing_dist / point) and new_sl < pos.sl:
                        if (pos.sl - new_sl) >= atr_trailing_step:
                            modify_sl(pos.ticket, new_sl, pos.tp)
                            logger.debug(f"📈 Twin-Trailing Enhanced Trailing SL: {new_sl:.2f} (Ticket: {pos.ticket}, R: {profit_r:.2f})")
            
            except Exception as e:
                logger.error(f"Error managing trailing stop for position {pos.ticket}: {e}")
                continue
            finally:
                # Clean up closed positions
                try:
                    if pos.ticket not in [p.ticket for p in get_positions(symbol)]:
                        _partial_profit_manager.remove_ticket(pos.ticket)
                except:
                    pass
    
    except Exception as e:
        logger.error(f"Error in manage_trailing_stop_improved: {e}", exc_info=True)


def modify_sl(ticket: int, new_sl: float, tp: float):
    """Modify stop loss"""
    try:
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "sl": new_sl,
            "tp": tp,
        }
        
        result = mt5.order_send(request)
        
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.info(f"📈 SL moved to {new_sl:.2f} (Ticket: {ticket})")
            return True
        else:
            logger.warning(f"⚠️ Failed to modify SL: {result.comment} (Ticket: {ticket})")
            return False
    except Exception as e:
        logger.error(f"Error modifying SL: {e}")
        return False


class PartialProfitManager:
    """Track partial profit taking for positions"""
    
    def __init__(self):
        self.partial_closes = {}  # {ticket: {1r: bool, 2r: bool, 3r: bool}}
    
    def has_partial_close(self, ticket: int, level: str) -> bool:
        """Check if partial close already executed for this level"""
        return self.partial_closes.get(ticket, {}).get(level, False)
    
    def mark_partial_close(self, ticket: int, level: str):
        """Mark partial close as executed"""
        if ticket not in self.partial_closes:
            self.partial_closes[ticket] = {}
        self.partial_closes[ticket][level] = True
    
    def remove_ticket(self, ticket: int):
        """Remove ticket from tracking (position closed)"""
        if ticket in self.partial_closes:
            del self.partial_closes[ticket]


# Global partial profit manager instance
_partial_profit_manager = PartialProfitManager()


def calculate_trailing_levels(profit_r: float, current_atr: float, cfg) -> float:
    """
    Calculate trailing distance based on profit level (R)
    
    Args:
        profit_r: Profit in R (risk units)
        current_atr: Current ATR value
        cfg: Config object
        
    Returns:
        Trailing distance in price units
    """
    if not cfg.use_multiple_trailing_levels:
        return current_atr * 0.5  # Default trailing
    
    if profit_r >= 3.0:
        return current_atr * cfg.trailing_level_3r
    elif profit_r >= 2.0:
        return current_atr * cfg.trailing_level_2r
    elif profit_r >= 1.0:
        return current_atr * cfg.trailing_level_1r
    else:
        return current_atr * 0.3  # Before 1R, use tight trailing


def calculate_momentum_trailing(df: pd.DataFrame, current_price: float, 
                                 entry_price: float, direction: str, 
                                 current_atr: float, cfg) -> float:
    """
    Calculate trailing distance based on momentum
    
    Args:
        df: DataFrame with OHLCV
        current_price: Current price
        entry_price: Entry price
        direction: "BUY" or "SELL"
        current_atr: Current ATR
        cfg: Config object
        
    Returns:
        Adjusted trailing distance
    """
    if not cfg.use_momentum_trailing:
        return current_atr * 0.5  # Default
    
    try:
        # Calculate price momentum (last 3 bars)
        if len(df) < 3:
            return current_atr * 0.5
        
        price_change = abs(df['close'].iloc[-1] - df['close'].iloc[-3])
        momentum_ratio = price_change / current_atr if current_atr > 0 else 0
        
        # Calculate volume momentum
        if 'tick_volume' in df.columns:
            vol_avg = df['tick_volume'].rolling(10).mean().iloc[-1]
            current_vol = df['tick_volume'].iloc[-1]
            vol_ratio = current_vol / vol_avg if vol_avg > 0 else 1.0
        else:
            vol_ratio = 1.0
        
        # Strong momentum: wider trailing
        if momentum_ratio >= cfg.momentum_threshold and vol_ratio >= 1.2:
            return current_atr * 0.7
        # Weak momentum: tighter trailing
        elif momentum_ratio < 0.5:
            return current_atr * 0.3
        else:
            return current_atr * 0.5  # Normal
    except Exception as e:
        logger.debug(f"Error calculating momentum trailing: {e}")
        return current_atr * 0.5


def calculate_time_trailing(position_time: int, current_atr: float, cfg) -> float:
    """
    Calculate trailing distance based on position age
    
    Args:
        position_time: Position open time (Unix timestamp)
        current_atr: Current ATR
        cfg: Config object
        
    Returns:
        Adjusted trailing distance
    """
    if not cfg.use_time_trailing:
        return current_atr * 0.5  # Default
    
    try:
        pos_dt = datetime.fromtimestamp(position_time)
        age_hours = (datetime.now() - pos_dt).total_seconds() / 3600
        
        if age_hours < 1:
            return current_atr * cfg.early_trailing
        elif age_hours < 4:
            return current_atr * cfg.mid_trailing
        else:
            return current_atr * cfg.late_trailing
    except Exception as e:
        logger.debug(f"Error calculating time trailing: {e}")
        return current_atr * 0.5


def get_enhanced_structure_targets(df: pd.DataFrame, pos_type: int, 
                                  entry_price: float, current_price: float,
                                  current_atr: float) -> Optional[float]:
    """
    Get best structure-based trailing target from multiple sources
    
    Args:
        df: DataFrame with OHLCV
        pos_type: MT5 position type (BUY or SELL)
        entry_price: Entry price
        current_price: Current price
        current_atr: Current ATR
        
    Returns:
        Best trailing target price or None
    """
    try:
        smc_funcs = _get_smc_indicators()
        if not smc_funcs:
            return None
        
        targets = []
        
        # Get swing points
        swing_high, swing_low = smc_funcs['find_swing_points'](df)
        
        # Get S/R levels
        sr_levels = smc_funcs['get_sr_levels'](df)
        
        if pos_type == mt5.ORDER_TYPE_BUY:
            # For BUY: look for swing lows and support levels
            if swing_low and swing_low < entry_price and swing_low < current_price:
                targets.append(swing_low - (current_atr * 0.1))
            
            if sr_levels.get('s1') and sr_levels['s1'] < entry_price and sr_levels['s1'] < current_price:
                targets.append(sr_levels['s1'] - (current_atr * 0.1))
            
            if sr_levels.get('s2') and sr_levels['s2'] < entry_price and sr_levels['s2'] < current_price:
                targets.append(sr_levels['s2'] - (current_atr * 0.1))
        
        else:  # SELL
            # For SELL: look for swing highs and resistance levels
            if swing_high and swing_high > entry_price and swing_high > current_price:
                targets.append(swing_high + (current_atr * 0.1))
            
            if sr_levels.get('r1') and sr_levels['r1'] > entry_price and sr_levels['r1'] > current_price:
                targets.append(sr_levels['r1'] + (current_atr * 0.1))
            
            if sr_levels.get('r2') and sr_levels['r2'] > entry_price and sr_levels['r2'] > current_price:
                targets.append(sr_levels['r2'] + (current_atr * 0.1))
        
        # Return best target (closest to current price but below/above for BUY/SELL)
        if targets:
            if pos_type == mt5.ORDER_TYPE_BUY:
                valid_targets = [t for t in targets if t < current_price]
                return max(valid_targets) if valid_targets else None
            else:
                valid_targets = [t for t in targets if t > current_price]
                return min(valid_targets) if valid_targets else None
        
        return None
    except Exception as e:
        logger.debug(f"Error getting structure targets: {e}")
        return None


def execute_partial_profit(ticket: int, position, close_percent: float, 
                          symbol: str, point: float) -> bool:
    """
    Execute partial profit taking
    
    Args:
        ticket: Position ticket
        position: MT5 position object
        close_percent: Percentage to close (0.25 = 25%)
        symbol: Symbol name
        point: Symbol point value
        
    Returns:
        True if successful
    """
    try:
        close_volume = round(position.volume * close_percent, 2)
        if close_volume < 0.01:  # Minimum lot size
            return False
        
        # Ensure volume respects step
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info:
            vol_step = symbol_info.volume_step
            close_volume = round(close_volume / vol_step) * vol_step
            close_volume = max(vol_step, close_volume)
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": close_volume,
            "type": mt5.ORDER_TYPE_SELL if position.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY,
            "position": ticket,
            "deviation": 50,
            "magic": 123456,
            "comment": f"Partial {int(close_percent*100)}%",
            "type_time": mt5.ORDER_TIME_GTC,
        }
        
        result = mt5.order_send(request)
        
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.info(f"💰 Partial profit: Closed {close_percent*100:.0f}% ({close_volume} lot) - Ticket: {ticket}")
            return True
        else:
            logger.warning(f"⚠️ Failed partial profit: {result.comment}")
            return False
    except Exception as e:
        logger.error(f"Error executing partial profit: {e}")
        return False

