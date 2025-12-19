"""
SMC Indicators Module
=====================
Smart Money Concepts (SMC) analysis functions:
- Order Blocks (OB)
- Fair Value Gaps (FVG)
- Optimal Trade Entry (OTE)
- Liquidity Sweep
- Market Structure (BOS/CHoCH)
- Supply/Demand Zones
- Support/Resistance Levels
"""

import logging
import pandas as pd
from typing import List, Dict, Tuple, Optional
import numpy as np

logger = logging.getLogger(__name__)

# Import config - will be passed or imported from main module
try:
    from gold_smc_ai_bot import config
except ImportError:
    # Fallback if imported standalone
    config = None


def _get_config():
    """Get config object (handles import issues)"""
    global config
    if config is None:
        try:
            from gold_smc_ai_bot import config
        except ImportError:
            logger.error("Cannot import config from gold_smc_ai_bot")
            return None
    return config


def find_order_blocks(df: pd.DataFrame, ob_lookback: int = None, ob_max_age: int = None) -> Tuple[List[Dict], List[Dict]]:
    """
    Find Order Blocks (Bull & Bear) with IMPROVED filtering
    
    Improvements:
    - Volume profile analysis for validation
    - Time-based strength decay
    - Invalidation tracking
    - Confluence scoring (OB + FVG + S/R)
    
    Args:
        df: DataFrame with OHLCV data
        ob_lookback: Lookback period (uses config if None)
        ob_max_age: Maximum age for OB (uses config if None)
        
    Returns:
        Tuple of (bull_obs, bear_obs) lists with enhanced metadata
    """
    cfg = _get_config()
    if cfg is None:
        logger.error("Config not available for find_order_blocks")
        return [], []
    
    ob_lookback = ob_lookback or cfg.ob_lookback
    ob_max_age = ob_max_age or cfg.ob_max_age
    
    bull_obs = []
    bear_obs = []
    
    try:
        # Ensure required columns exist
        if 'is_bullish' not in df.columns or 'is_bearish' not in df.columns:
            logger.warning("Missing is_bullish/is_bearish columns, calculating indicators...")
            return [], []
        
        if len(df) < 4:
            return [], []
        
        # Calculate volume profile (volume moving average)
        vol_mean = df['tick_volume'].rolling(20).mean().iloc[-1] if len(df) >= 20 else df['tick_volume'].mean()
        vol_std = df['tick_volume'].rolling(20).std().iloc[-1] if len(df) >= 20 else 0
        
        current_close = df['close'].iloc[-1]
        current_index = len(df) - 1
        
        # Get S/R levels for confluence scoring
        sr_levels = get_sr_levels(df)
        
        for i in range(3, min(ob_lookback, len(df) - 1)):
            idx = -i
            if abs(idx) > len(df) or abs(idx - 1) > len(df):
                continue
            
            ob_index = current_index + idx - 1
            
            try:
                # Bullish Order Block
                if abs(idx - 1) <= len(df) and abs(idx) <= len(df):
                    pos_idx = len(df) + idx if idx < 0 else idx
                    pos_idx_prev = len(df) + (idx - 1) if (idx - 1) < 0 else (idx - 1)
                    
                    if (pos_idx_prev >= 0 and pos_idx >= 0 and
                        pos_idx_prev < len(df) and pos_idx < len(df) and
                        df['is_bearish'].iloc[pos_idx_prev] and
                        df['is_bullish'].iloc[pos_idx] and
                        df['close'].iloc[pos_idx] > df['high'].iloc[pos_idx_prev]):
                        
                        # Enhanced volume validation (volume profile analysis)
                        volume_at_break = df['tick_volume'].iloc[pos_idx]
                        volume_ratio = volume_at_break / vol_mean if vol_mean > 0 else 1.0
                        
                        # Require volume spike (at least 1.2x average, or 1.5x if high volatility)
                        min_volume_ratio = 1.5 if vol_std > vol_mean * 0.5 else 1.2
                        if volume_ratio < min_volume_ratio:
                            continue
                        
                        ob_top = df['high'].iloc[pos_idx_prev]
                        ob_bottom = df['low'].iloc[pos_idx_prev]
                        ob_time = df.index[pos_idx_prev]
                        ob_age = current_index - ob_index
                        
                        # Enhanced strength calculation (volume + price move)
                        price_move = abs(df['close'].iloc[pos_idx] - df['close'].iloc[pos_idx_prev])
                        atr_value = df['atr'].iloc[pos_idx] if 'atr' in df.columns else (ob_top - ob_bottom)
                        move_ratio = price_move / atr_value if atr_value > 0 else 0
                        
                        # Strength: volume (0-2) + price move (0-1)
                        volume_strength = min(2, volume_ratio - 1.0)
                        move_strength = min(1, move_ratio)
                        ob_strength = volume_strength + move_strength
                        
                        # Check invalidation (enhanced)
                        invalidated = False
                        invalidated_count = 0
                        if ob_index < current_index:
                            for check_idx in range(ob_index + 1, current_index + 1):
                                if check_idx < len(df):
                                    if df['close'].iloc[check_idx] < ob_bottom:
                                        invalidated = True
                                        invalidated_count += 1
                                    # Partial invalidation (price entered but didn't break)
                                    elif ob_bottom <= df['close'].iloc[check_idx] <= ob_top:
                                        invalidated_count += 0.5
                        
                        # Confluence scoring (OB near S/R = stronger)
                        confluence_score = 0
                        ob_mid = (ob_top + ob_bottom) / 2
                        if sr_levels.get('s1'):
                            dist_to_s1 = abs(ob_mid - sr_levels['s1'])
                            if dist_to_s1 < (ob_top - ob_bottom):
                                confluence_score += 1
                        
                        if not invalidated and ob_strength >= 1.5:  # Minimum strength threshold
                            # Time-based strength decay
                            age_ratio = 1.0 - (ob_age / ob_max_age) * 0.6  # More aggressive decay
                            
                            # Final weight: strength * age * confluence
                            final_weight = ob_strength * age_ratio * (1.0 + confluence_score * 0.2)
                            
                            bull_obs.append({
                                'top': ob_top,
                                'bottom': ob_bottom,
                                'time': ob_time,
                                'strength': ob_strength,
                                'age': ob_age,
                                'index': ob_index,
                                'weight': final_weight,
                                'confluence': confluence_score,
                                'volume_ratio': volume_ratio,
                                'invalidated': invalidated,
                                'partial_fills': invalidated_count
                            })
                
                # Bearish Order Block (similar logic)
                if abs(idx - 1) <= len(df) and abs(idx) <= len(df):
                    pos_idx = len(df) + idx if idx < 0 else idx
                    pos_idx_prev = len(df) + (idx - 1) if (idx - 1) < 0 else (idx - 1)
                    
                    if (pos_idx_prev >= 0 and pos_idx >= 0 and
                        pos_idx_prev < len(df) and pos_idx < len(df) and
                        df['is_bullish'].iloc[pos_idx_prev] and
                        df['is_bearish'].iloc[pos_idx] and
                        df['close'].iloc[pos_idx] < df['low'].iloc[pos_idx_prev]):
                        
                        # Enhanced volume validation
                        volume_at_break = df['tick_volume'].iloc[pos_idx]
                        volume_ratio = volume_at_break / vol_mean if vol_mean > 0 else 1.0
                        
                        min_volume_ratio = 1.5 if vol_std > vol_mean * 0.5 else 1.2
                        if volume_ratio < min_volume_ratio:
                            continue
                        
                        ob_top = df['high'].iloc[pos_idx_prev]
                        ob_bottom = df['low'].iloc[pos_idx_prev]
                        ob_time = df.index[pos_idx_prev]
                        ob_age = current_index - ob_index
                        
                        # Enhanced strength calculation
                        price_move = abs(df['close'].iloc[pos_idx] - df['close'].iloc[pos_idx_prev])
                        atr_value = df['atr'].iloc[pos_idx] if 'atr' in df.columns else (ob_top - ob_bottom)
                        move_ratio = price_move / atr_value if atr_value > 0 else 0
                        
                        volume_strength = min(2, volume_ratio - 1.0)
                        move_strength = min(1, move_ratio)
                        ob_strength = volume_strength + move_strength
                        
                        # Check invalidation
                        invalidated = False
                        invalidated_count = 0
                        if ob_index < current_index:
                            for check_idx in range(ob_index + 1, current_index + 1):
                                if check_idx < len(df):
                                    if df['close'].iloc[check_idx] > ob_top:
                                        invalidated = True
                                        invalidated_count += 1
                                    elif ob_bottom <= df['close'].iloc[check_idx] <= ob_top:
                                        invalidated_count += 0.5
                        
                        # Confluence scoring
                        confluence_score = 0
                        ob_mid = (ob_top + ob_bottom) / 2
                        if sr_levels.get('r1'):
                            dist_to_r1 = abs(ob_mid - sr_levels['r1'])
                            if dist_to_r1 < (ob_top - ob_bottom):
                                confluence_score += 1
                        
                        if not invalidated and ob_strength >= 1.5:
                            age_ratio = 1.0 - (ob_age / ob_max_age) * 0.6
                            final_weight = ob_strength * age_ratio * (1.0 + confluence_score * 0.2)
                            
                            bear_obs.append({
                                'top': ob_top,
                                'bottom': ob_bottom,
                                'time': ob_time,
                                'strength': ob_strength,
                                'age': ob_age,
                                'index': ob_index,
                                'weight': final_weight,
                                'confluence': confluence_score,
                                'volume_ratio': volume_ratio,
                                'invalidated': invalidated,
                                'partial_fills': invalidated_count
                            })
                            
            except Exception as e:
                logger.debug(f"Error processing OB at index {idx}: {e}")
                continue
        
        # Sort by weight (highest first)
        bull_obs.sort(key=lambda x: -x.get('weight', 0))
        bear_obs.sort(key=lambda x: -x.get('weight', 0))
        
        # Return top 5 strongest
        return bull_obs[:5], bear_obs[:5]
        
    except Exception as e:
        logger.error(f"Error in find_order_blocks: {e}", exc_info=True)
        return [], []


def find_fvg(df: pd.DataFrame, fvg_min_size: float = None, fvg_lookback: int = None) -> Tuple[List[Dict], List[Dict]]:
    """
    Find Fair Value Gaps (Bull & Bear) with IMPROVED detection
    
    Improvements:
    - Volume confirmation (FVG must have volume spike)
    - Time validation (FVG must not be too old)
    - Partial fill detection (track if FVG is partially filled)
    - FVG strength scoring
    
    Args:
        df: DataFrame with OHLCV data
        fvg_min_size: Minimum gap size multiplier (uses config if None)
        fvg_lookback: Lookback period (uses config if None)
        
    Returns:
        Tuple of (bull_fvgs, bear_fvgs) lists with enhanced metadata
    """
    cfg = _get_config()
    if cfg is None:
        logger.error("Config not available for find_fvg")
        return [], []
    
    fvg_min_size = fvg_min_size or cfg.fvg_min_size
    fvg_lookback = fvg_lookback or cfg.fvg_lookback
    
    bull_fvgs = []
    bear_fvgs = []
    
    try:
        if len(df) < 10:
            return [], []
        
        atr = df['atr'].iloc[-1] if 'atr' in df.columns else 1.0
        min_gap = atr * fvg_min_size
        
        # Calculate volume profile for validation
        vol_mean = df['tick_volume'].rolling(20).mean().iloc[-1] if len(df) >= 20 else df['tick_volume'].mean()
        current_index = len(df) - 1
        
        for i in range(2, min(fvg_lookback, len(df) - 1)):
            idx = -i
            
            try:
                # Bullish FVG
                if df['low'].iloc[idx] > df['high'].iloc[idx - 2]:
                    gap_size = df['low'].iloc[idx] - df['high'].iloc[idx - 2]
                    if gap_size >= min_gap:
                        # Volume confirmation - check volume at gap creation
                        volume_at_gap = df['tick_volume'].iloc[idx]
                        volume_ratio = volume_at_gap / vol_mean if vol_mean > 0 else 1.0
                        
                        # Require volume spike (at least 1.3x average)
                        if volume_ratio < 1.3:
                            continue
                        
                        # Time validation - FVG age
                        fvg_age = current_index - (current_index + idx)
                        
                        # Check for partial fill
                        partial_fill = False
                        fill_ratio = 0.0
                        if idx < -1:  # Not the most recent
                            # Check if price has entered the FVG
                            fvg_top = df['low'].iloc[idx]
                            fvg_bottom = df['high'].iloc[idx - 2]
                            
                            for check_idx in range(idx + 1, 0):  # From gap to current
                                if check_idx >= -len(df):
                                    check_close = df['close'].iloc[check_idx]
                                    if fvg_bottom <= check_close <= fvg_top:
                                        partial_fill = True
                                        # Calculate fill ratio
                                        filled = min(fvg_top, check_close) - max(fvg_bottom, check_close)
                                        fill_ratio = filled / gap_size if gap_size > 0 else 0
                                        break
                        
                        # FVG strength scoring
                        # Base strength from gap size (normalized to ATR)
                        size_strength = min(2.0, gap_size / atr)
                        # Volume strength
                        volume_strength = min(1.0, (volume_ratio - 1.0) * 0.5)
                        # Age penalty (older = weaker)
                        age_penalty = max(0.5, 1.0 - (fvg_age / fvg_lookback) * 0.5)
                        # Fill penalty (partially filled = weaker)
                        fill_penalty = 1.0 - (fill_ratio * 0.5)
                        
                        fvg_strength = (size_strength + volume_strength) * age_penalty * fill_penalty
                        
                        # Only include strong FVGs
                        if fvg_strength >= 1.0:
                            bull_fvgs.append({
                                'top': df['low'].iloc[idx],
                                'bottom': df['high'].iloc[idx - 2],
                                'time': df.index[idx - 1],
                                'size': gap_size,
                                'strength': fvg_strength,
                                'age': fvg_age,
                                'volume_ratio': volume_ratio,
                                'partial_fill': partial_fill,
                                'fill_ratio': fill_ratio
                            })
                
                # Bearish FVG (similar logic)
                if df['high'].iloc[idx] < df['low'].iloc[idx - 2]:
                    gap_size = df['low'].iloc[idx - 2] - df['high'].iloc[idx]
                    if gap_size >= min_gap:
                        # Volume confirmation
                        volume_at_gap = df['tick_volume'].iloc[idx]
                        volume_ratio = volume_at_gap / vol_mean if vol_mean > 0 else 1.0
                        
                        if volume_ratio < 1.3:
                            continue
                        
                        # Time validation
                        fvg_age = current_index - (current_index + idx)
                        
                        # Check for partial fill
                        partial_fill = False
                        fill_ratio = 0.0
                        if idx < -1:
                            fvg_top = df['low'].iloc[idx - 2]
                            fvg_bottom = df['high'].iloc[idx]
                            
                            for check_idx in range(idx + 1, 0):
                                if check_idx >= -len(df):
                                    check_close = df['close'].iloc[check_idx]
                                    if fvg_bottom <= check_close <= fvg_top:
                                        partial_fill = True
                                        filled = min(fvg_top, check_close) - max(fvg_bottom, check_close)
                                        fill_ratio = filled / gap_size if gap_size > 0 else 0
                                        break
                        
                        # FVG strength scoring
                        size_strength = min(2.0, gap_size / atr)
                        volume_strength = min(1.0, (volume_ratio - 1.0) * 0.5)
                        age_penalty = max(0.5, 1.0 - (fvg_age / fvg_lookback) * 0.5)
                        fill_penalty = 1.0 - (fill_ratio * 0.5)
                        
                        fvg_strength = (size_strength + volume_strength) * age_penalty * fill_penalty
                        
                        if fvg_strength >= 1.0:
                            bear_fvgs.append({
                                'top': df['low'].iloc[idx - 2],
                                'bottom': df['high'].iloc[idx],
                                'time': df.index[idx - 1],
                                'size': gap_size,
                                'strength': fvg_strength,
                                'age': fvg_age,
                                'volume_ratio': volume_ratio,
                                'partial_fill': partial_fill,
                                'fill_ratio': fill_ratio
                            })
                        
            except Exception as e:
                logger.debug(f"Error processing FVG at index {idx}: {e}")
                continue
        
        # Sort by strength (highest first)
        bull_fvgs.sort(key=lambda x: -x.get('strength', 0))
        bear_fvgs.sort(key=lambda x: -x.get('strength', 0))
        
        return bull_fvgs[:5], bear_fvgs[:5]
        
    except Exception as e:
        logger.error(f"Error in find_fvg: {e}", exc_info=True)
        return [], []


def get_ote_zone(df: pd.DataFrame, fib_lookback: int = None) -> Tuple[float, float, float, float]:
    """
    Calculate Fibonacci OTE Zone (0.618 - 0.786)
    
    Args:
        df: DataFrame with OHLCV data
        fib_lookback: Lookback period (uses config if None)
        
    Returns:
        Tuple of (fib_618_up, fib_786_up, fib_618_down, fib_786_down)
    """
    cfg = _get_config()
    if cfg is None:
        logger.error("Config not available for get_ote_zone")
        return 0.0, 0.0, 0.0, 0.0
    
    fib_lookback = fib_lookback or cfg.fib_lookback
    
    try:
        high = df['high'].tail(fib_lookback).max()
        low = df['low'].tail(fib_lookback).min()
        range_val = high - low
        
        fib_618_up = high - range_val * 0.618
        fib_786_up = high - range_val * 0.786
        
        fib_618_down = low + range_val * 0.618
        fib_786_down = low + range_val * 0.786
        
        return fib_618_up, fib_786_up, fib_618_down, fib_786_down
        
    except Exception as e:
        logger.error(f"Error in get_ote_zone: {e}", exc_info=True)
        return 0.0, 0.0, 0.0, 0.0


def is_in_buy_ote(price: float, df: pd.DataFrame) -> bool:
    """Check if price is in OTE Zone for Buy"""
    try:
        fib_618_up, fib_786_up, _, _ = get_ote_zone(df)
        return fib_786_up <= price <= fib_618_up
    except Exception as e:
        logger.error(f"Error in is_in_buy_ote: {e}", exc_info=True)
        return False


def is_in_sell_ote(price: float, df: pd.DataFrame) -> bool:
    """Check if price is in OTE Zone for Sell"""
    try:
        _, _, fib_618_down, fib_786_down = get_ote_zone(df)
        return fib_618_down <= price <= fib_786_down
    except Exception as e:
        logger.error(f"Error in is_in_sell_ote: {e}", exc_info=True)
        return False


def detect_liquidity_sweep(df: pd.DataFrame, lookback: int = 20) -> Tuple[bool, bool]:
    """
    Detect Liquidity Sweep
    
    Args:
        df: DataFrame with OHLCV data
        lookback: Lookback period
        
    Returns:
        Tuple of (buy_sweep, sell_sweep)
    """
    buy_sweep = False
    sell_sweep = False
    
    try:
        if len(df) < lookback + 2:
            return False, False
        
        recent_low = df['low'].tail(lookback).min()
        current_low = df['low'].iloc[-1]
        current_close = df['close'].iloc[-1]
        prev_close = df['close'].iloc[-2]
        
        if current_low < recent_low and current_close > prev_close and df['is_bullish'].iloc[-1]:
            buy_sweep = True
        
        recent_high = df['high'].tail(lookback).max()
        current_high = df['high'].iloc[-1]
        
        if current_high > recent_high and current_close < prev_close and df['is_bearish'].iloc[-1]:
            sell_sweep = True
            
    except Exception as e:
        logger.error(f"Error in detect_liquidity_sweep: {e}", exc_info=True)
    
    return buy_sweep, sell_sweep


def find_swing_points(df: pd.DataFrame, pivot_left_bars: int = None, pivot_right_bars: int = None) -> Tuple[Optional[float], Optional[float]]:
    """
    Find Swing High/Low
    
    Args:
        df: DataFrame with OHLCV data
        pivot_left_bars: Left bars for pivot (uses config if None)
        pivot_right_bars: Right bars for pivot (uses config if None)
        
    Returns:
        Tuple of (swing_high, swing_low)
    """
    cfg = _get_config()
    if cfg is None:
        logger.error("Config not available for find_swing_points")
        return None, None
    
    pivot_left_bars = pivot_left_bars or cfg.pivot_left_bars
    pivot_right_bars = pivot_right_bars or cfg.pivot_right_bars
    
    swing_high = None
    swing_low = None
    
    try:
        for i in range(len(df) - pivot_right_bars - 1, pivot_left_bars, -1):
            if swing_high is None:
                is_swing_high = True
                for j in range(1, pivot_left_bars + 1):
                    if df['high'].iloc[i] <= df['high'].iloc[i - j]:
                        is_swing_high = False
                        break
                for j in range(1, pivot_right_bars + 1):
                    if df['high'].iloc[i] <= df['high'].iloc[i + j]:
                        is_swing_high = False
                        break
                if is_swing_high:
                    swing_high = df['high'].iloc[i]
            
            if swing_low is None:
                is_swing_low = True
                for j in range(1, pivot_left_bars + 1):
                    if df['low'].iloc[i] >= df['low'].iloc[i - j]:
                        is_swing_low = False
                        break
                for j in range(1, pivot_right_bars + 1):
                    if df['low'].iloc[i] >= df['low'].iloc[i + j]:
                        is_swing_low = False
                        break
                if is_swing_low:
                    swing_low = df['low'].iloc[i]
            
            if swing_high is not None and swing_low is not None:
                break
        
    except Exception as e:
        logger.error(f"Error in find_swing_points: {e}", exc_info=True)
    
    return swing_high, swing_low


def get_market_structure(df: pd.DataFrame, swing_high: float, swing_low: float) -> str:
    """
    Analyze Market Structure
    
    Args:
        df: DataFrame with OHLCV data
        swing_high: Swing high price
        swing_low: Swing low price
        
    Returns:
        Market structure string
    """
    try:
        if swing_high is None or swing_low is None:
            return "RANGING"
        
        current_close = df['close'].iloc[-1]
        prev_close = df['close'].iloc[-2]
        
        if current_close > swing_high and prev_close <= swing_high:
            return "BOS_UP"
        elif current_close < swing_low and prev_close >= swing_low:
            return "BOS_DOWN"
        elif current_close > swing_high:
            return "BULLISH"
        elif current_close < swing_low:
            return "BEARISH"
        else:
            return "RANGING"
            
    except Exception as e:
        logger.error(f"Error in get_market_structure: {e}", exc_info=True)
        return "RANGING"


def get_premium_discount(df: pd.DataFrame, lookback: int = 50) -> str:
    """
    Analyze Premium/Discount Zone
    
    Args:
        df: DataFrame with OHLCV data
        lookback: Lookback period
        
    Returns:
        "PREMIUM", "DISCOUNT", or "MID"
    """
    try:
        high = df['high'].tail(lookback).max()
        low = df['low'].tail(lookback).min()
        mid = (high + low) / 2
        current = df['close'].iloc[-1]
        
        if current > mid:
            return "PREMIUM"
        elif current < mid:
            return "DISCOUNT"
        else:
            return "MID"
            
    except Exception as e:
        logger.error(f"Error in get_premium_discount: {e}", exc_info=True)
        return "MID"


def find_demand_zones(df: pd.DataFrame, lookback: int = 50) -> List[Dict]:
    """
    Find Demand Zones (support zones where price bounces up)
    
    Args:
        df: DataFrame with OHLCV data
        lookback: Lookback period
        
    Returns:
        List of demand zone dictionaries
    """
    demand_zones = []
    
    try:
        if df is None or len(df) < lookback + 4:
            return demand_zones
        
        for i in range(lookback, len(df) - 3):
            if (df['close'].iloc[i] < df['open'].iloc[i] and
                df['close'].iloc[i+1] > df['open'].iloc[i+1] and
                df['close'].iloc[i+1] > df['high'].iloc[i] and
                df['close'].iloc[i+2] > df['close'].iloc[i+1]):
                
                zone = {
                    'type': 'DEMAND',
                    'high': df['open'].iloc[i],
                    'low': df['low'].iloc[i],
                    'index': i,
                    'strength': abs(df['close'].iloc[i+1] - df['low'].iloc[i])
                }
                demand_zones.append(zone)
        
        demand_zones = sorted(demand_zones, key=lambda x: x['index'], reverse=True)[:5]
        
    except Exception as e:
        logger.error(f"Error in find_demand_zones: {e}", exc_info=True)
    
    return demand_zones


def find_supply_zones(df: pd.DataFrame, lookback: int = 50) -> List[Dict]:
    """
    Find Supply Zones (resistance zones where price bounces down)
    
    Args:
        df: DataFrame with OHLCV data
        lookback: Lookback period
        
    Returns:
        List of supply zone dictionaries
    """
    supply_zones = []
    
    try:
        if df is None or len(df) < lookback + 4:
            return supply_zones
        
        for i in range(lookback, len(df) - 3):
            if (df['close'].iloc[i] > df['open'].iloc[i] and
                df['close'].iloc[i+1] < df['open'].iloc[i+1] and
                df['close'].iloc[i+1] < df['low'].iloc[i] and
                df['close'].iloc[i+2] < df['close'].iloc[i+1]):
                
                zone = {
                    'type': 'SUPPLY',
                    'high': df['high'].iloc[i],
                    'low': df['open'].iloc[i],
                    'index': i,
                    'strength': abs(df['high'].iloc[i] - df['close'].iloc[i+1])
                }
                supply_zones.append(zone)
        
        supply_zones = sorted(supply_zones, key=lambda x: x['index'], reverse=True)[:5]
        
    except Exception as e:
        logger.error(f"Error in find_supply_zones: {e}", exc_info=True)
    
    return supply_zones


def is_in_demand_zone(price: float, df: pd.DataFrame) -> Tuple[bool, Optional[Dict]]:
    """Check if price is in a Demand Zone"""
    try:
        demand_zones = find_demand_zones(df)
        for zone in demand_zones:
            if zone['low'] <= price <= zone['high']:
                return True, zone
        return False, None
    except Exception as e:
        logger.error(f"Error in is_in_demand_zone: {e}", exc_info=True)
        return False, None


def is_in_supply_zone(price: float, df: pd.DataFrame) -> Tuple[bool, Optional[Dict]]:
    """Check if price is in a Supply Zone"""
    try:
        supply_zones = find_supply_zones(df)
        for zone in supply_zones:
            if zone['low'] <= price <= zone['high']:
                return True, zone
        return False, None
    except Exception as e:
        logger.error(f"Error in is_in_supply_zone: {e}", exc_info=True)
        return False, None


def find_support_resistance(df: pd.DataFrame, lookback: int = 100, sensitivity: float = 0.5) -> Dict:
    """
    Find Support/Resistance levels with IMPROVED detection
    
    Improvements:
    - Touch count tracking (S/R touched multiple times = stronger)
    - Bounce strength calculation (how strong price bounces)
    - Zone width calculation (S/R zone instead of single level)
    - Time-based strength (recent S/R = stronger)
    
    Args:
        df: DataFrame with OHLCV data
        lookback: Lookback period
        sensitivity: Sensitivity for level clustering
        
    Returns:
        Dictionary with 'supports' and 'resistances' lists with metadata
    """
    supports = []
    resistances = []
    
    try:
        if len(df) < lookback + 4:
            return {'supports': [], 'resistances': []}
        
        highs = df['high'].tail(lookback).values
        lows = df['low'].tail(lookback).values
        closes = df['close'].tail(lookback).values
        volumes = df['tick_volume'].tail(lookback).values if 'tick_volume' in df.columns else np.ones(len(highs))
        current_atr = df['atr'].iloc[-1] if 'atr' in df.columns else 1.0
        
        # Find Local Highs (Resistance) with index tracking
        resistance_candidates = []
        for i in range(2, len(highs) - 2):
            if (highs[i] > highs[i-1] and highs[i] > highs[i-2] and
                highs[i] > highs[i+1] and highs[i] > highs[i+2]):
                resistance_candidates.append({
                    'price': highs[i],
                    'index': i,
                    'volume': volumes[i]
                })
        
        # Find Local Lows (Support) with index tracking
        support_candidates = []
        for i in range(2, len(lows) - 2):
            if (lows[i] < lows[i-1] and lows[i] < lows[i-2] and
                lows[i] < lows[i+1] and lows[i] < lows[i+2]):
                support_candidates.append({
                    'price': lows[i],
                    'index': i,
                    'volume': volumes[i]
                })
        
        # Cluster and analyze supports
        if len(support_candidates) > 0:
            support_candidates = sorted(support_candidates, key=lambda x: x['price'])
            clustered_supports = []
            current_cluster = [support_candidates[0]]
            
            for s in support_candidates[1:]:
                if abs(s['price'] - current_cluster[-1]['price']) / current_cluster[-1]['price'] < sensitivity:
                    current_cluster.append(s)
                else:
                    # Analyze cluster
                    cluster_price = np.mean([c['price'] for c in current_cluster])
                    cluster_indices = [c['index'] for c in current_cluster]
                    cluster_volumes = [c['volume'] for c in current_cluster]
                    
                    # Calculate touch count (how many times price touched this level)
                    touch_count = len(current_cluster)
                    
                    # Calculate bounce strength (average volume at bounces)
                    avg_bounce_volume = np.mean(cluster_volumes) if cluster_volumes else 0
                    vol_mean = np.mean(volumes)
                    bounce_strength = avg_bounce_volume / vol_mean if vol_mean > 0 else 1.0
                    
                    # Calculate zone width (ATR-based)
                    zone_width = current_atr * 0.3  # 0.3 ATR zone
                    
                    # Time-based strength (more recent = stronger)
                    most_recent_idx = max(cluster_indices)
                    age = len(highs) - most_recent_idx
                    time_strength = max(0.5, 1.0 - (age / lookback) * 0.5)
                    
                    # Final strength score
                    strength = (touch_count * 0.4 + bounce_strength * 0.3 + time_strength * 0.3)
                    
                    clustered_supports.append({
                        'price': cluster_price,
                        'zone_top': cluster_price + zone_width / 2,
                        'zone_bottom': cluster_price - zone_width / 2,
                        'touch_count': touch_count,
                        'bounce_strength': bounce_strength,
                        'strength': strength,
                        'age': age
                    })
                    
                    current_cluster = [s]
            
            # Process last cluster
            if current_cluster:
                cluster_price = np.mean([c['price'] for c in current_cluster])
                cluster_indices = [c['index'] for c in current_cluster]
                cluster_volumes = [c['volume'] for c in current_cluster]
                touch_count = len(current_cluster)
                avg_bounce_volume = np.mean(cluster_volumes) if cluster_volumes else 0
                vol_mean = np.mean(volumes)
                bounce_strength = avg_bounce_volume / vol_mean if vol_mean > 0 else 1.0
                zone_width = current_atr * 0.3
                most_recent_idx = max(cluster_indices)
                age = len(highs) - most_recent_idx
                time_strength = max(0.5, 1.0 - (age / lookback) * 0.5)
                strength = (touch_count * 0.4 + bounce_strength * 0.3 + time_strength * 0.3)
                
                clustered_supports.append({
                    'price': cluster_price,
                    'zone_top': cluster_price + zone_width / 2,
                    'zone_bottom': cluster_price - zone_width / 2,
                    'touch_count': touch_count,
                    'bounce_strength': bounce_strength,
                    'strength': strength,
                    'age': age
                })
            
            # Sort by strength and return top 5
            clustered_supports.sort(key=lambda x: -x['strength'])
            supports = [s['price'] for s in clustered_supports[:5]]
        
        # Cluster and analyze resistances (similar logic)
        if len(resistance_candidates) > 0:
            resistance_candidates = sorted(resistance_candidates, key=lambda x: x['price'])
            clustered_resistances = []
            current_cluster = [resistance_candidates[0]]
            
            for r in resistance_candidates[1:]:
                if abs(r['price'] - current_cluster[-1]['price']) / current_cluster[-1]['price'] < sensitivity:
                    current_cluster.append(r)
                else:
                    cluster_price = np.mean([c['price'] for c in current_cluster])
                    cluster_indices = [c['index'] for c in current_cluster]
                    cluster_volumes = [c['volume'] for c in current_cluster]
                    touch_count = len(current_cluster)
                    avg_bounce_volume = np.mean(cluster_volumes) if cluster_volumes else 0
                    vol_mean = np.mean(volumes)
                    bounce_strength = avg_bounce_volume / vol_mean if vol_mean > 0 else 1.0
                    zone_width = current_atr * 0.3
                    most_recent_idx = max(cluster_indices)
                    age = len(highs) - most_recent_idx
                    time_strength = max(0.5, 1.0 - (age / lookback) * 0.5)
                    strength = (touch_count * 0.4 + bounce_strength * 0.3 + time_strength * 0.3)
                    
                    clustered_resistances.append({
                        'price': cluster_price,
                        'zone_top': cluster_price + zone_width / 2,
                        'zone_bottom': cluster_price - zone_width / 2,
                        'touch_count': touch_count,
                        'bounce_strength': bounce_strength,
                        'strength': strength,
                        'age': age
                    })
                    
                    current_cluster = [r]
            
            if current_cluster:
                cluster_price = np.mean([c['price'] for c in current_cluster])
                cluster_indices = [c['index'] for c in current_cluster]
                cluster_volumes = [c['volume'] for c in current_cluster]
                touch_count = len(current_cluster)
                avg_bounce_volume = np.mean(cluster_volumes) if cluster_volumes else 0
                vol_mean = np.mean(volumes)
                bounce_strength = avg_bounce_volume / vol_mean if vol_mean > 0 else 1.0
                zone_width = current_atr * 0.3
                most_recent_idx = max(cluster_indices)
                age = len(highs) - most_recent_idx
                time_strength = max(0.5, 1.0 - (age / lookback) * 0.5)
                strength = (touch_count * 0.4 + bounce_strength * 0.3 + time_strength * 0.3)
                
                clustered_resistances.append({
                    'price': cluster_price,
                    'zone_top': cluster_price + zone_width / 2,
                    'zone_bottom': cluster_price - zone_width / 2,
                    'touch_count': touch_count,
                    'bounce_strength': bounce_strength,
                    'strength': strength,
                    'age': age
                })
            
            clustered_resistances.sort(key=lambda x: -x['strength'])
            resistances = [r['price'] for r in clustered_resistances[:5]]
        
        # Return with primary levels (s1, r1)
        result = {
            'supports': supports[:5],
            'resistances': resistances[:5]
        }
        
        # Add primary levels for backward compatibility
        if supports:
            result['s1'] = supports[0]
        if resistances:
            result['r1'] = resistances[0]
        
        return result
        
    except Exception as e:
        logger.error(f"Error in find_support_resistance: {e}", exc_info=True)
        return {'supports': [], 'resistances': [], 's1': None, 'r1': None}


def get_sr_levels(df: pd.DataFrame) -> Dict:
    """
    Get Support/Resistance levels (wrapper for find_support_resistance)
    
    Args:
        df: DataFrame with OHLCV data
        
    Returns:
        Dictionary with 'supports' and 'resistances' lists
    """
    return find_support_resistance(df)


def detect_bos(df: pd.DataFrame, lookback: int = 20) -> Dict:
    """
    Detect Break of Structure (BOS)
    
    Args:
        df: DataFrame with OHLCV data
        lookback: Lookback period
        
    Returns:
        Dictionary with BOS detection results
    """
    result = {
        'bos_up': False,
        'bos_down': False,
        'level': None,
        'index': None
    }
    
    try:
        if len(df) < lookback + 2:
            return result
        
        swing_high = df['high'].tail(lookback).max()
        swing_low = df['low'].tail(lookback).min()
        
        current_close = df['close'].iloc[-1]
        prev_close = df['close'].iloc[-2]
        
        # BOS UP: Price breaks above Swing High
        if current_close > swing_high and prev_close <= swing_high:
            result['bos_up'] = True
            result['level'] = swing_high
            result['index'] = len(df) - 1
        
        # BOS DOWN: Price breaks below Swing Low
        elif current_close < swing_low and prev_close >= swing_low:
            result['bos_down'] = True
            result['level'] = swing_low
            result['index'] = len(df) - 1
            
    except Exception as e:
        logger.error(f"Error in detect_bos: {e}", exc_info=True)
    
    return result


def detect_choch(df: pd.DataFrame, lookback: int = 30) -> Dict:
    """
    Detect Change of Character (CHoCH) - Trend change
    
    Args:
        df: DataFrame with OHLCV data
        lookback: Lookback period
        
    Returns:
        Dictionary with CHoCH detection results
    """
    result = {
        'choch_bullish': False,
        'choch_bearish': False,
        'prev_trend': None,
        'new_trend': None
    }
    
    try:
        if len(df) < lookback + 15:
            return result
        
        # Calculate trend from EMA
        if 'ema20' in df.columns:
            ema20_series = df['ema20']
        else:
            ema20_series = df['close'].ewm(span=20, adjust=False).mean()
        
        if 'ema50' in df.columns:
            ema50_series = df['ema50']
        else:
            ema50_series = df['close'].ewm(span=50, adjust=False).mean()
        
        # Ensure we have enough data - check actual length
        actual_length = min(len(ema20_series), len(ema50_series))
        if actual_length < lookback:
            return result
        
        # Slice safely - use actual available length
        slice_length = min(lookback, actual_length)
        ema20 = ema20_series.iloc[-slice_length:]
        ema50 = ema50_series.iloc[-slice_length:]
        
        # Ensure we have enough data for trend calculation (need at least 15 bars)
        if len(ema20) < 15 or len(ema50) < 15:
            return result
        
        # Previous trend (10 bars ago)
        prev_ema20 = ema20.iloc[-15:-5].mean()
        prev_ema50 = ema50.iloc[-15:-5].mean()
        prev_trend = "UP" if prev_ema20 > prev_ema50 else "DOWN"
        
        # Current trend (last 5 bars)
        if len(ema20) < 5 or len(ema50) < 5:
            return result
        curr_ema20 = ema20.iloc[-5:].mean()
        curr_ema50 = ema50.iloc[-5:].mean()
        curr_trend = "UP" if curr_ema20 > curr_ema50 else "DOWN"
        
        result['prev_trend'] = prev_trend
        result['new_trend'] = curr_trend
        
        # CHoCH occurs when trend changes
        if prev_trend == "DOWN" and curr_trend == "UP":
            result['choch_bullish'] = True
        elif prev_trend == "UP" and curr_trend == "DOWN":
            result['choch_bearish'] = True
            
    except Exception as e:
        logger.error(f"Error in detect_choch: {e}", exc_info=True)
    
    return result


def get_structure_analysis(df: pd.DataFrame) -> Dict:
    """
    Complete market structure analysis
    
    Args:
        df: DataFrame with OHLCV data
        
    Returns:
        Dictionary with structure analysis results
    """
    try:
        bos = detect_bos(df)
        choch = detect_choch(df)
        swing_high, swing_low = find_swing_points(df)
        
        # Determine structure
        structure = "RANGING"
        if bos['bos_up'] or choch['choch_bullish']:
            structure = "BULLISH_BOS" if bos['bos_up'] else "BULLISH_CHOCH"
        elif bos['bos_down'] or choch['choch_bearish']:
            structure = "BEARISH_BOS" if bos['bos_down'] else "BEARISH_CHOCH"
        elif choch['new_trend'] == "UP":
            structure = "UPTREND"
        elif choch['new_trend'] == "DOWN":
            structure = "DOWNTREND"
        
        return {
            'structure': structure,
            'bos': bos,
            'choch': choch,
            'swing_high': swing_high,
            'swing_low': swing_low
        }
        
    except Exception as e:
        logger.error(f"Error in get_structure_analysis: {e}", exc_info=True)
        return {
            'structure': 'RANGING',
            'bos': {'bos_up': False, 'bos_down': False},
            'choch': {'choch_bullish': False, 'choch_bearish': False},
            'swing_high': None,
            'swing_low': None
        }

