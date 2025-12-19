"""
Trade Executor Module
=====================
Trade execution functions with comprehensive error handling:
- open_trade() - Open trades with safety checks
- modify_sl() - Modify stop loss
- manage_trailing_stop() - Trailing stop management
- check_structure_change() - Check for structure changes
"""

import logging
from typing import Dict, Tuple, Optional
from datetime import datetime
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time

logger = logging.getLogger(__name__)

# Import dependencies (avoid circular import - use lazy import for main file items)
try:
    from mt5_connection import (
        get_positions, get_current_price, get_symbol_info, 
        ensure_mt5_connected, safe_order_send, get_account_info
    )
    from risk_manager import can_trade, calculate_dynamic_lot_size, check_margin_requirement
    from smc_indicators import detect_bos, detect_choch
    try:
        import pandas_ta as ta
    except ImportError:
        ta = None
        logger.debug("pandas_ta not available - some features may be limited")
except ImportError as e:
    logger.error(f"Cannot import dependencies for trade_executor: {e}")
    ta = None

# Main file items will be imported lazily to avoid circular import
config = None
trade_logger = None
main_logger = logger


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


def _get_globals():
    """Get global variables"""
    try:
        from gold_smc_ai_bot import ticket_entry_type_map, ticket_signal_map
        return ticket_entry_type_map, ticket_signal_map
    except ImportError:
        logger.warning("Cannot import global variables")
        return {}, {}


def _get_send_discord_alert():
    """Get send_discord_alert function"""
    try:
        from gold_smc_ai_bot import send_discord_alert
        return send_discord_alert
    except ImportError:
        logger.warning("send_discord_alert not available")
        return lambda *args, **kwargs: None


def _get_get_candles():
    """Get get_candles function"""
    try:
        from gold_smc_ai_bot import get_candles
        return get_candles
    except ImportError:
        logger.warning("get_candles not available")
        return None


def _get_calculate_indicators():
    """Get calculate_indicators function"""
    try:
        from gold_smc_ai_bot import calculate_indicators
        return calculate_indicators
    except ImportError:
        logger.warning("calculate_indicators not available")
        return lambda df: df


def _get_get_lot_multiplier():
    """Get get_lot_multiplier function"""
    try:
        from gold_smc_ai_bot import get_lot_multiplier
        return get_lot_multiplier
    except ImportError:
        logger.warning("get_lot_multiplier not available")
        return lambda x: 1.0


def _get_quality_max_score():
    """Get QUALITY_MAX_SCORE constant"""
    try:
        from gold_smc_ai_bot import QUALITY_MAX_SCORE
        return QUALITY_MAX_SCORE
    except ImportError:
        logger.warning("QUALITY_MAX_SCORE not available")
        return 14


def create_safe_comment(entry_type: str, order_type: str, quality: int) -> str:
    """
    Create MT5-safe comment (max 31 chars, alphanumeric + underscore only)
    
    Args:
        entry_type: Entry type string
        order_type: Order type (Scalper/Runner)
        quality: Quality score
        
    Returns:
        Safe comment string
    """
    try:
        # Shorten entry type if needed
        entry_short = entry_type.replace('_', '').replace('AI_HIGH_CONFIDENCE', 'AI').replace(
            'STRUCTURE_BREAK', 'BOS').replace('TREND_FOLLOWING', 'TREND').replace(
            'LIQUIDITY_SWEEP', 'SWEEP').replace('ORDER_BLOCK', 'OB')[:8]
        order_short = order_type[:3]  # Scalper -> Sca, Runner -> Run
        # Format: "SMC{entry}{order}Q{quality}" (max 31 chars)
        comment = f"SMC{entry_short}{order_short}Q{quality}"
        # Ensure max 31 characters (MT5 limit) and only alphanumeric + underscore
        comment = ''.join(c if c.isalnum() or c == '_' else '' for c in comment)
        return comment[:31]
    except Exception as e:
        logger.error(f"Error creating safe comment: {e}")
        return f"SMC{quality}"


def _check_ai_high_confidence_safety(signal: dict, symbol: str) -> Tuple[bool, str]:
    """
    Enhanced safety checks for AI_HIGH_CONFIDENCE entry type
    
    Returns:
        Tuple of (is_safe, reason)
    """
    try:
        quality = signal.get('quality', 0)
        ai_confidence = signal.get('ai_confidence', 0)
        
        # 1. Minimum Quality Score Requirement
        min_quality_for_ai_high = 8
        if quality < min_quality_for_ai_high:
            return False, f"Quality {quality}/14 < {min_quality_for_ai_high}"
        
        # 2. Structure Alignment Check
        structure = signal.get('structure', '')
        direction = signal.get('direction', '')
        structure_ok = False
        if direction == "BUY":
            structure_ok = structure in ["UPTREND", "CHOCH_BULL", "RANGING"] or signal.get('bos_signal', False) or signal.get('choch_signal', False)
        elif direction == "SELL":
            structure_ok = structure in ["DOWNTREND", "CHOCH_BEAR", "RANGING"] or signal.get('bos_signal', False) or signal.get('choch_signal', False)
        
        if quality < 10 and not structure_ok:
            return False, f"Low quality ({quality}/14) without structure support"
        
        # 3. Zone Requirement
        zone_count = sum([signal.get('in_ob', False), signal.get('in_fvg', False), signal.get('in_ote', False)])
        if quality < 10 and zone_count < 2:
            return False, f"Quality {quality}/14 requires at least 2 zones (has {zone_count})"
        
        # 4. Spread Check
        symbol_info = get_symbol_info(symbol)
        if symbol_info:
            tick = mt5.symbol_info_tick(symbol)
            if tick:
                spread = tick.ask - tick.bid
                spread_pips = spread / symbol_info.point
                max_spread_pips = 50
                if spread_pips > max_spread_pips:
                    return False, f"Spread too wide ({spread_pips:.1f} points > {max_spread_pips})"
        
        # 5. Consecutive Loss Protection
        logger_obj = _get_trade_logger()
        if logger_obj:
            consecutive_losses = logger_obj.get_consecutive_losses()
            if consecutive_losses >= 2:
                return False, f"{consecutive_losses} consecutive losses (risk protection)"
        
        # 6. AI Confidence Check
        if quality < 10 and ai_confidence < 0.85:
            return False, f"Quality {quality}/14 requires AI confidence >= 85% (has {ai_confidence*100:.1f}%)"
        
        return True, "All checks passed"
        
    except Exception as e:
        logger.error(f"Error in _check_ai_high_confidence_safety: {e}", exc_info=True)
        return False, f"Error in safety checks: {e}"


def _check_fvg_safety(signal: dict, symbol: str) -> Tuple[bool, str]:
    """
    Safety checks for FVG entry type
    
    Returns:
        Tuple of (is_safe, reason)
    """
    try:
        quality = signal.get('quality', 0)
        ai_confidence = signal.get('ai_confidence', 0)
        
        # 1. Minimum Quality Requirement
        min_quality_for_fvg = 8
        if quality < min_quality_for_fvg:
            return False, f"Quality {quality}/14 < {min_quality_for_fvg}"
        
        # 2. Structure Alignment Check
        structure = signal.get('structure', '')
        direction = signal.get('direction', '')
        structure_ok = False
        if direction == "BUY":
            structure_ok = structure in ["UPTREND", "CHOCH_BULL", "RANGING"] or signal.get('bos_signal', False) or signal.get('choch_signal', False)
        elif direction == "SELL":
            structure_ok = structure in ["DOWNTREND", "CHOCH_BEAR", "RANGING"] or signal.get('bos_signal', False) or signal.get('choch_signal', False)
        
        if quality < 10 and not structure_ok:
            return False, f"Quality {quality}/14 < 10 without structure support"
        
        # 3. Zone Requirement
        zone_count = sum([signal.get('in_ob', False), signal.get('in_fvg', False), signal.get('in_ote', False)])
        if quality < 10 and zone_count < 2:
            return False, f"Quality {quality}/14 < 10 requires at least 2 zones (has {zone_count})"
        
        # 4. AI Confidence Requirement
        if quality < 10 and ai_confidence < 0.75:
            return False, f"Quality {quality}/14 < 10 requires AI confidence >= 75% (has {ai_confidence*100:.1f}%)"
        
        # 5. Spread Check
        symbol_info = get_symbol_info(symbol)
        if symbol_info:
            tick = mt5.symbol_info_tick(symbol)
            if tick:
                spread = tick.ask - tick.bid
                spread_pips = spread / symbol_info.point
                max_spread_pips = 50
                if spread_pips > max_spread_pips:
                    return False, f"Spread too wide ({spread_pips:.1f} points > {max_spread_pips})"
        
        return True, "All checks passed"
        
    except Exception as e:
        logger.error(f"Error in _check_fvg_safety: {e}", exc_info=True)
        return False, f"Error in safety checks: {e}"


def _check_order_block_safety(signal: dict, symbol: str) -> Tuple[bool, str]:
    """
    Safety checks for ORDER_BLOCK entry type - ต้องการการยืนยันเพิ่มเติม
    เพราะคุณภาพสัญญาณอาจไม่ดี
    
    Returns:
        Tuple of (is_safe, reason)
    """
    try:
        quality = signal.get('quality', 0)
        ai_confidence = signal.get('ai_confidence', 0)
        direction = signal.get('direction', '')
        structure = signal.get('structure', '')
        
        # 1. Minimum Quality Requirement (เข้มงวดกว่า FVG)
        min_quality_for_ob = 9
        if quality < min_quality_for_ob:
            return False, f"Quality {quality}/14 < {min_quality_for_ob} (ต้องการคุณภาพสูง)"
        
        # 2. Structure Alignment Check (บังคับ)
        structure_ok = False
        if direction == "BUY":
            structure_ok = structure in ["UPTREND", "CHOCH_BULL", "BOS_UP", "BULLISH", "BULLISH_BOS", "BULLISH_CHOCH"] or signal.get('bos', False) or signal.get('choch', False)
        elif direction == "SELL":
            structure_ok = structure in ["DOWNTREND", "CHOCH_BEAR", "BOS_DOWN", "BEARISH", "BEARISH_BOS", "BEARISH_CHOCH"] or signal.get('bos', False) or signal.get('choch', False)
        
        if not structure_ok:
            return False, f"Structure ไม่สอดคล้อง: {structure} (ต้องการ UPTREND/DOWNTREND/BOS/CHoCH)"
        
        # 3. Zone Confirmation - ต้องมี zone อื่นๆ ร่วมด้วย (ไม่ใช่แค่ OB อย่างเดียว)
        zone_count = sum([
            signal.get('in_ob', False), 
            signal.get('in_fvg', False), 
            signal.get('in_ote', False),
            signal.get('in_demand', False) if direction == "BUY" else False,
            signal.get('in_supply', False) if direction == "SELL" else False,
            signal.get('near_support', False) if direction == "BUY" else False,
            signal.get('near_resistance', False) if direction == "SELL" else False
        ])
        
        # ต้องมีอย่างน้อย 2 zones (OB + อีก 1 zone)
        if zone_count < 2:
            return False, f"ต้องการการยืนยันจากหลาย zone (มี {zone_count} zones, ต้องการอย่างน้อย 2)"
        
        # 4. AI Confidence Requirement
        min_ai_confidence = 0.70
        if ai_confidence < min_ai_confidence:
            return False, f"AI confidence ต่ำเกินไป: {ai_confidence*100:.1f}% < {min_ai_confidence*100:.0f}%"
        
        # 5. AI Direction Alignment
        ai_direction = signal.get('ai_direction', 'NEUTRAL')
        if direction == "BUY" and ai_direction == "DOWN":
            return False, f"AI direction ขัดแย้ง: BUY signal แต่ AI = DOWN"
        elif direction == "SELL" and ai_direction == "UP":
            return False, f"AI direction ขัดแย้ง: SELL signal แต่ AI = UP"
        
        # 6. Confluence Check - ต้องมีหลายปัจจัยมาบรรจบกัน
        confluence_factors = 0
        
        # Structure factors
        if signal.get('bos', False) or signal.get('choch', False):
            confluence_factors += 1
        
        # Zone factors (นับเฉพาะ zone ที่ไม่ใช่ OB)
        if signal.get('in_fvg', False):
            confluence_factors += 1
        if signal.get('in_ote', False):
            confluence_factors += 1
        if direction == "BUY" and signal.get('in_demand', False):
            confluence_factors += 1
        if direction == "SELL" and signal.get('in_supply', False):
            confluence_factors += 1
        if direction == "BUY" and signal.get('near_support', False):
            confluence_factors += 1
        if direction == "SELL" and signal.get('near_resistance', False):
            confluence_factors += 1
        
        # Liquidity sweep
        if signal.get('liq_sweep', False):
            confluence_factors += 1
        
        # ต้องมีอย่างน้อย 2 confluence factors (นอกเหนือจาก OB)
        if confluence_factors < 2:
            return False, f"Confluence ไม่เพียงพอ: มี {confluence_factors} factors (ต้องการอย่างน้อย 2)"
        
        # 7. Spread Check
        symbol_info = get_symbol_info(symbol)
        if symbol_info:
            tick = mt5.symbol_info_tick(symbol)
            if tick:
                spread = tick.ask - tick.bid
                spread_pips = spread / symbol_info.point
                max_spread_pips = 50
                if spread_pips > max_spread_pips:
                    return False, f"Spread กว้างเกินไป: {spread_pips:.1f} points > {max_spread_pips}"
        
        # 8. Quality vs AI Confidence Balance
        # ถ้า quality ต่ำ (9-10) ต้องมี AI confidence สูง
        if quality < 11 and ai_confidence < 0.75:
            return False, f"Quality {quality}/14 ต่ำ ต้องมี AI confidence >= 75% (มี {ai_confidence*100:.1f}%)"
        
        return True, "All confirmation checks passed"
        
    except Exception as e:
        logger.error(f"Error in _check_order_block_safety: {e}", exc_info=True)
        return False, f"Error in safety checks: {e}"


def open_trade(signal: dict) -> bool:
    """
    Open trade with comprehensive error handling and safety checks
    
    Args:
        signal: Trading signal dictionary
        
    Returns:
        True if trade opened successfully, False otherwise
    """
    try:
        cfg = _get_config()
        if cfg is None:
            logger.error("Cannot open trade: config not available")
            return False
        
        symbol = cfg.symbol
        
        # Ensure MT5 connection
        if not ensure_mt5_connected():
            logger.error("Cannot open trade: MT5 not connected")
            return False
        
        # Safety checks
        can_trade_now, reason = can_trade(symbol)
        if not can_trade_now:
            logger.warning(reason)
            return False
        
        # Check max trades
        positions = get_positions(symbol)
        if len(positions) >= cfg.max_trades:
            logger.warning(f"⚠️ Max trades reached ({cfg.max_trades})")
            return False
        
        # Get symbol info
        symbol_info = get_symbol_info(symbol)
        if symbol_info is None:
            logger.error(f"Symbol {symbol} not found")
            return False
        
        # Entry type safety checks
        entry_type = signal.get('entry_type', 'STANDARD')
        quality = signal.get('quality', 0)
        ai_confidence = signal.get('ai_confidence', 0)
        
        if entry_type == "AI_HIGH_CONFIDENCE":
            is_safe, reason = _check_ai_high_confidence_safety(signal, symbol)
            if not is_safe:
                logger.warning(f"⚠️ AI_HIGH_CONFIDENCE blocked: {reason}")
                return False
            logger.info(f"✅ AI_HIGH_CONFIDENCE safety checks passed: Quality={quality}/14, AI={ai_confidence*100:.1f}%")
        
        elif entry_type == "FVG":
            is_safe, reason = _check_fvg_safety(signal, symbol)
            if not is_safe:
                logger.warning(f"⚠️ FVG blocked: {reason}")
                return False
            logger.info(f"✅ FVG safety checks passed: Quality={quality}/14, AI={ai_confidence*100:.1f}%")
        
        elif entry_type == "ORDER_BLOCK":
            is_safe, reason = _check_order_block_safety(signal, symbol)
            if not is_safe:
                logger.warning(f"⚠️ ORDER_BLOCK blocked: {reason}")
                return False
            logger.info(f"✅ ORDER_BLOCK confirmation passed: Quality={quality}/14, AI={ai_confidence*100:.1f}%")
        
        # Get current price
        bid, ask = get_current_price(symbol)
        if bid == 0.0 or ask == 0.0:
            logger.error(f"Cannot get current price for {symbol}")
            return False
        
        price = ask if signal['direction'] == 'BUY' else bid
        
        # Enforce minimum risk:reward
        if cfg.min_risk_reward > 0:
            rr_denominator = abs(price - signal['sl'])
            if rr_denominator == 0:
                logger.warning("⚠️ Invalid SL (zero distance)")
                return False
            rr = abs(signal['tp'] - price) / rr_denominator
            if rr < cfg.min_risk_reward:
                logger.warning(f"⚠️ Skipping trade, R:R {rr:.2f} below min {cfg.min_risk_reward}")
                return False
        
        # Calculate dynamic lot size
        sl_distance = abs(price - signal['sl'])
        sl_pips = sl_distance / symbol_info.point
        
        # Calculate ADX and ATR z-score
        adx_value = None
        atr_z_value = None
        try:
            get_candles_fn = _get_get_candles()
            calculate_indicators_fn = _get_calculate_indicators()
            if get_candles_fn:
                df_recent = get_candles_fn(symbol, cfg.timeframe, 100)
                if df_recent is not None and len(df_recent) >= 50:
                    df_recent = calculate_indicators_fn(df_recent)
                    if ta is not None:
                        adx_series = ta.trend.adx(df_recent['high'], df_recent['low'], df_recent['close'], window=14)
                        adx_value = adx_series.iloc[-1] if len(adx_series) > 0 else None
                    
                    if 'atr' in df_recent.columns:
                        atr_mean = df_recent['atr'].rolling(50).mean().iloc[-1]
                        atr_std = df_recent['atr'].rolling(50).std().iloc[-1]
                        current_atr = df_recent['atr'].iloc[-1]
                        if atr_std > 0:
                            atr_z_value = (current_atr - atr_mean) / atr_std
        except Exception as e:
            logger.debug(f"Could not calculate ADX/ATR_z: {e}")
        
        # Determine lot size
        if 'lot_size' in signal and signal['lot_size'] > 0:
            lot_size = signal['lot_size']
            logger.info(f"🧠 AI Lot: {lot_size} | {signal.get('ai_reasoning', 'AI calculated')}")
        elif cfg.use_dynamic_lot:
            lot_size = calculate_dynamic_lot_size(sl_pips, adx=adx_value, atr_z=atr_z_value)
            logger.info(f"📊 Dynamic Lot: {lot_size} (Risk: {cfg.risk_per_trade_percent}%)")
        else:
            lot_size = cfg.lot_size
        
        # Entry type lot multiplier
        get_lot_multiplier_fn = _get_get_lot_multiplier()
        base_multiplier = get_lot_multiplier_fn(entry_type)
        if entry_type == "AI_HIGH_CONFIDENCE":
            lot_multiplier = 1.0  # Always use normal lot for safety
        else:
            lot_multiplier = base_multiplier
        
        original_lot_size = lot_size
        lot_size = lot_size * lot_multiplier
        
        # Round lot size
        min_volume = symbol_info.volume_min
        vol_step = symbol_info.volume_step
        lot_size = max(min_volume, round(lot_size / vol_step) * vol_step)
        
        # Check margin
        account = get_account_info()
        if account:
            margin_required = mt5.order_calc_margin(
                mt5.ORDER_TYPE_BUY if signal['direction'] == 'BUY' else mt5.ORDER_TYPE_SELL,
                symbol,
                lot_size,
                price
            )
            if margin_required is not None:
                free_margin = account.get('free_margin', 0)
                if free_margin < margin_required * 1.1:
                    logger.warning(f"⚠️ Insufficient margin: Free=${free_margin:.2f}, Required=${margin_required:.2f}")
                    return False
        
        # Determine strategy (Twin vs Standard)
        use_twin_trading = False
        strategy_reason = "Standard"
        
        if signal['quality'] >= 9:
            use_twin_trading = True
            strategy_reason = "High Quality Score (>=9)"
        elif signal.get('ai_confidence', 0) >= 0.8:
            use_twin_trading = True
            strategy_reason = "High AI Confidence (>=80%)"
        
        logger.info(f"🤔 Strategy: {'Twin Trading (Split)' if use_twin_trading else 'Standard (Single)'} | Reason: {strategy_reason}")
        
        # Prepare orders
        order_type = mt5.ORDER_TYPE_BUY if signal['direction'] == 'BUY' else mt5.ORDER_TYPE_SELL
        
        # Get filling mode
        filling_mode = symbol_info.filling_mode
        if filling_mode & 1:
            filling_type = mt5.ORDER_FILLING_FOK
        elif filling_mode & 2:
            filling_type = mt5.ORDER_FILLING_IOC
        else:
            filling_type = mt5.ORDER_FILLING_FOK
        
        orders_to_open = []
        
        if use_twin_trading:
            split_lot = float(lot_size) / 2.0
            split_lot = round(split_lot / vol_step) * vol_step
            
            if split_lot < min_volume:
                split_lot = min_volume
                logger.warning(f"⚠️ Split lot too small, using min lot: {split_lot}")
            
            # Check margin for twin trading
            if account:
                margin_per_position = mt5.order_calc_margin(order_type, symbol, split_lot, price)
                if margin_per_position is None:
                    margin_per_position = 0
                
                margin_required_twin = margin_per_position * 2
                free_margin = account.get('free_margin', 0)
                
                if free_margin < margin_required_twin * 1.1:
                    logger.warning(f"⚠️ Insufficient margin for Twin Trading, reverting to Standard")
                    use_twin_trading = False
                    strategy_reason = "Insufficient margin (reverted from Twin)"
            
            if use_twin_trading:
                entry_type_str = signal.get('entry_type', 'STANDARD')
                orders_to_open = [
                    {"name": "Scalper", "lot": split_lot, "tp": signal['tp'], "comment": create_safe_comment(entry_type_str, "Scalper", signal['quality'])},
                    {"name": "Runner", "lot": split_lot, "tp": 0.0, "comment": create_safe_comment(entry_type_str, "Runner", signal['quality'])}
                ]
        
        if not use_twin_trading:
            entry_type_str = signal.get('entry_type', 'STANDARD')
            orders_to_open = [
                {"name": "Scalper", "lot": float(lot_size), "tp": signal['tp'], "comment": create_safe_comment(entry_type_str, "Scalper", signal['quality'])}
            ]
        
        # Send orders
        success_count = 0
        ticket_entry_type_map, ticket_signal_map = _get_globals()
        
        for order_cfg in orders_to_open:
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": order_cfg['lot'],
                "type": order_type,
                "price": price,
                "sl": signal['sl'],
                "tp": order_cfg['tp'],
                "deviation": 50,
                "magic": 123456,
                "comment": order_cfg['comment'],
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": filling_type,
            }
            
            logger.info(f"📤 Sending {order_cfg['name']} Order: {signal['direction']} {order_cfg['lot']} lot")
            
            # Use safe_order_send with retry logic
            result = safe_order_send(request, max_retries=3)
            
            if result is None:
                logger.error(f"❌ {order_cfg['name']} Order failed: result is None")
                continue
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"❌ {order_cfg['name']} Order failed: {result.retcode} - {result.comment}")
                continue
            
            success_count += 1
            
            # Store entry type and signal
            entry_type = signal.get('entry_type', 'STANDARD')
            ticket_entry_type_map[result.order] = entry_type
            ticket_signal_map[result.order] = {
                'signal': signal.copy(),
                'entry_time': datetime.now().isoformat(),
                'entry_price': price
            }
            
            # Log trade
            logger_obj = _get_trade_logger()
            if logger_obj:
                logger_obj.log_trade({
                    'ticket': result.order,
                    'type': order_cfg['name'],
                    'direction': signal['direction'],
                    'price': price,
                    'lot_size': order_cfg['lot'],
                    'sl': signal['sl'],
                    'tp': order_cfg['tp'],
                    'quality': signal['quality'],
                    'ai_direction': signal.get('ai_direction', 'N/A'),
                    'ai_confidence': signal.get('ai_confidence', 0),
                    'entry_type': entry_type,
                })
            
            # Send Discord alert
            try:
                send_discord_alert_fn = _get_send_discord_alert()
                send_discord_alert_fn(
                    title=f"🚀 NEW TRADE: {signal['direction']} {symbol} - {order_cfg['name']}",
                    description=f"✅ Opened {order_cfg['name']} position\n• Ticket: {result.order}\n• Lot: {order_cfg['lot']}",
                    color=0x00ff00 if signal['direction'] == 'BUY' else 0xff0000
                )
            except Exception as e:
                logger.debug(f"Discord alert failed: {e}")
        
        if success_count == 0:
            return False
        
        logger.info(f"🎯 Trade executed ({success_count}/{len(orders_to_open)})")
        return True
        
    except Exception as e:
        logger.error(f"Error in open_trade: {e}", exc_info=True)
        return False


def modify_sl(ticket: int, new_sl: float, tp: float) -> bool:
    """
    Modify stop loss and take profit for a position
    
    Args:
        ticket: Position ticket
        new_sl: New stop loss price
        tp: Take profit price (unchanged)
        
    Returns:
        True if successful, False otherwise
    """
    try:
        if not ensure_mt5_connected():
            logger.error("Cannot modify SL: MT5 not connected")
            return False
        
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "sl": new_sl,
            "tp": tp,
        }
        
        result = safe_order_send(request, max_retries=2)
        
        if result is None:
            logger.warning(f"⚠️ Failed to modify SL for ticket {ticket}: result is None")
            return False
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.warning(f"⚠️ Failed to modify SL for ticket {ticket}: {result.retcode} - {result.comment}")
            return False
        
        return True
        
    except Exception as e:
        logger.error(f"Error in modify_sl: {e}", exc_info=True)
        return False


def manage_trailing_stop():
    """
    Manage trailing stop for open positions with adaptive distance
    """
    try:
        cfg = _get_config()
        if cfg is None:
            return
        
        if not cfg.use_trailing_stop:
            return
        
        if not ensure_mt5_connected():
            return
        
        positions = get_positions(cfg.symbol)
        if not positions:
            return
        
        symbol_info = get_symbol_info(cfg.symbol)
        if symbol_info is None:
            return
        
        point = symbol_info.point
        
        for pos in positions:
            try:
                bid, ask = get_current_price(cfg.symbol)
                if bid == 0.0 or ask == 0.0:
                    continue
                
                is_runner = "Runner" in pos.comment
                
                if pos.type == mt5.ORDER_TYPE_BUY:
                    current_price = bid
                    profit_points = (current_price - pos.price_open) / point
                    
                    # Breakeven logic
                    breakeven_trigger_points = 50
                    if profit_points >= breakeven_trigger_points and pos.sl < pos.price_open:
                        new_sl = pos.price_open + (5 * point)
                        if modify_sl(pos.ticket, new_sl, pos.tp):
                            logger.info(f"🛡️ Breakeven secured! Ticket: {pos.ticket}, New SL: {new_sl:.2f}")
                    
                    # Trailing stop
                    trailing_start_points = 50
                    sl_at_breakeven = pos.sl >= pos.price_open
                    profit_sufficient = profit_points >= trailing_start_points
                    
                    if (sl_at_breakeven or profit_sufficient) and profit_points >= trailing_start_points:
                        # Adaptive trailing distance
                        if profit_points < 100:
                            trailing_distance = 50 * point
                        elif profit_points < 200:
                            trailing_distance = 80 * point
                        elif profit_points < 400:
                            trailing_distance = 100 * point
                        else:
                            trailing_distance = 150 * point
                        
                        if is_runner:
                            trailing_distance *= 1.5
                        
                        trailing_step = 20 * point
                        current_sl_distance = current_price - pos.sl
                        
                        if current_sl_distance > (trailing_distance + trailing_step):
                            new_sl = current_price - trailing_distance
                            if new_sl > pos.sl and new_sl > pos.price_open:
                                if modify_sl(pos.ticket, new_sl, pos.tp):
                                    logger.info(f"📈 Trailing Stop: Ticket {pos.ticket}, New SL: {new_sl:.2f}")
                
                elif pos.type == mt5.ORDER_TYPE_SELL:
                    current_price = ask
                    profit_points = (pos.price_open - current_price) / point
                    
                    # Breakeven logic
                    breakeven_trigger_points = 50
                    if profit_points >= breakeven_trigger_points and (pos.sl > pos.price_open or pos.sl == 0):
                        new_sl = pos.price_open - (5 * point)
                        if modify_sl(pos.ticket, new_sl, pos.tp):
                            logger.info(f"🛡️ Breakeven secured! Ticket: {pos.ticket}, New SL: {new_sl:.2f}")
                    
                    # Trailing stop
                    trailing_start_points = 50
                    sl_at_breakeven = pos.sl <= pos.price_open
                    profit_sufficient = profit_points >= trailing_start_points
                    
                    if (sl_at_breakeven or profit_sufficient) and profit_points >= trailing_start_points:
                        # Adaptive trailing distance
                        if profit_points < 100:
                            trailing_distance = 50 * point
                        elif profit_points < 200:
                            trailing_distance = 80 * point
                        elif profit_points < 400:
                            trailing_distance = 100 * point
                        else:
                            trailing_distance = 150 * point
                        
                        if is_runner:
                            trailing_distance *= 1.5
                        
                        trailing_step = 20 * point
                        current_sl_distance = pos.sl - current_price
                        
                        if current_sl_distance > (trailing_distance + trailing_step):
                            new_sl = current_price + trailing_distance
                            if new_sl < pos.sl and new_sl < pos.price_open:
                                if modify_sl(pos.ticket, new_sl, pos.tp):
                                    logger.info(f"📈 Trailing Stop: Ticket {pos.ticket}, New SL: {new_sl:.2f}")
            
            except Exception as e:
                logger.error(f"Error managing trailing stop for ticket {pos.ticket}: {e}")
                continue
        
    except Exception as e:
        logger.error(f"Error in manage_trailing_stop: {e}", exc_info=True)


def check_structure_change(position, df: pd.DataFrame, current_ai_direction: str) -> Tuple[bool, str]:
    """
    Check if market structure or AI direction has changed
    
    Args:
        position: MT5 position object
        df: DataFrame with market data
        current_ai_direction: Current AI direction
        
    Returns:
        Tuple of (should_close, reason)
    """
    try:
        cfg = _get_config()
        if cfg is None:
            return False, ""
        
        ticket_entry_type_map, ticket_signal_map = _get_globals()
        
        ticket = position.ticket
        position_direction = "BUY" if position.type == mt5.ORDER_TYPE_BUY else "SELL"
        
        # Check if position is in loss
        symbol_info = get_symbol_info(cfg.symbol)
        if symbol_info is None:
            return False, ""
        
        point = symbol_info.point
        bid, ask = get_current_price(cfg.symbol)
        if bid == 0.0 or ask == 0.0:
            return False, ""
        
        current_price = bid if position.type == mt5.ORDER_TYPE_BUY else ask
        
        if position.type == mt5.ORDER_TYPE_BUY:
            profit_pips = (current_price - position.price_open) / point
        else:
            profit_pips = (position.price_open - current_price) / point
        
        # Only check if in loss
        if profit_pips >= 0:
            return False, ""
        
        # Check AI direction change
        if ticket in ticket_signal_map:
            entry_ai_direction = ticket_signal_map[ticket].get('signal', {}).get('ai_direction', 'NEUTRAL')
            
            if position_direction == "BUY" and current_ai_direction == "DOWN":
                if entry_ai_direction != "DOWN":
                    return True, f"AI Direction Changed: {entry_ai_direction} → {current_ai_direction}"
            elif position_direction == "SELL" and current_ai_direction == "UP":
                if entry_ai_direction != "UP":
                    return True, f"AI Direction Changed: {entry_ai_direction} → {current_ai_direction}"
        
        # Check BOS/CHoCH
        try:
            bos = detect_bos(df)
            choch = detect_choch(df)
            
            if position_direction == "SELL" and bos['bos_up']:
                return True, "BOS UP detected (opposite to SELL position)"
            elif position_direction == "BUY" and bos['bos_down']:
                return True, "BOS DOWN detected (opposite to BUY position)"
            
            if position_direction == "SELL" and choch['choch_bullish']:
                return True, "CHoCH Bullish detected (opposite to SELL position)"
            elif position_direction == "BUY" and choch['choch_bearish']:
                return True, "CHoCH Bearish detected (opposite to BUY position)"
        
        except Exception as e:
            logger.debug(f"Error checking structure change: {e}")
        
        return False, ""
        
    except Exception as e:
        logger.error(f"Error in check_structure_change: {e}", exc_info=True)
        return False, ""

