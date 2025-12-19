"""
Entry Signal Evaluator Module
==============================
Centralized entry condition evaluation with priority system
"""

import logging
from typing import Dict, Optional, Tuple, List
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Lazy imports to avoid circular dependencies
def _get_config():
    try:
        from gold_smc_ai_bot import config
        return config
    except ImportError:
        return None

def _get_smc_indicators():
    try:
        from smc_indicators import (
            find_order_blocks, find_fvg, is_in_buy_ote, is_in_sell_ote,
            detect_liquidity_sweep, is_in_demand_zone, is_in_supply_zone,
            get_sr_levels, detect_bos, detect_choch, find_swing_points,
            get_market_structure
        )
        return {
            'find_order_blocks': find_order_blocks,
            'find_fvg': find_fvg,
            'is_in_buy_ote': is_in_buy_ote,
            'is_in_sell_ote': is_in_sell_ote,
            'detect_liquidity_sweep': detect_liquidity_sweep,
            'is_in_demand_zone': is_in_demand_zone,
            'is_in_supply_zone': is_in_supply_zone,
            'get_sr_levels': get_sr_levels,
            'detect_bos': detect_bos,
            'detect_choch': detect_choch,
            'find_swing_points': find_swing_points,
            'get_market_structure': get_market_structure
        }
    except ImportError:
        logger.error("Cannot import SMC indicators")
        return None


class EntrySignalEvaluator:
    """
    Centralized entry signal evaluation with priority system
    
    Entry Types (Priority Order):
    1. STRUCTURE_BREAK - BOS/CHoCH signals (Priority 1)
    2. ORDER_BLOCK - Order Block Zone (Priority 2)
    3. FVG - Fair Value Gap (Priority 2)
    4. TREND_FOLLOWING - Trend alignment with zones (Priority 3)
    5. CONFLUENCE - Multiple zones overlap 3+ (Priority 3)
    6. OTE - Optimal Trade Entry zone (Priority 4)
    7. LIQUIDITY_SWEEP - After Liquidity Sweep (Priority 4)
    8. MOMENTUM - Strong momentum with volume (Priority 5)
    9. SIDEWAY - Sideway strategy at S/R (Priority 5)
    10. REVERSAL - Structure reversal signals (Priority 5)
    11. STANDARD - Standard entry conditions (Priority 5)
    
    Note: AI_HIGH_CONFIDENCE was removed as it consistently resulted in losses
    """
    
    def __init__(self):
        self.config = _get_config()
        self.smc_funcs = _get_smc_indicators()
        
    def evaluate_entry(self, df: pd.DataFrame, ai_direction: str, ai_confidence: float,
                      quality_threshold: int = None, ai_threshold: float = None) -> Optional[Dict]:
        """
        Evaluate entry conditions and return best signal with priority
        
        Returns:
            Signal dict with entry_type, priority, and quality score
        """
        if self.smc_funcs is None or self.config is None:
            return None
            
        min_quality = quality_threshold if quality_threshold is not None else self.config.min_quality_score
        ai_conf_threshold = ai_threshold if ai_threshold is not None else self.config.ai_confidence_threshold
        
        current_close = df['close'].iloc[-1]
        current_atr = df['atr'].iloc[-1] if df['atr'].iloc[-1] > 0 else 1.0
        current_rsi = df['rsi'].iloc[-1]
        
        # Get market structure
        swing_high, swing_low = self.smc_funcs['find_swing_points'](df)
        if swing_high is None or swing_low is None:
            return None
            
        structure = self.smc_funcs['get_market_structure'](df, swing_high, swing_low)
        
        # Get SMC zones
        bull_obs, bear_obs = self.smc_funcs['find_order_blocks'](df)
        bull_fvgs, bear_fvgs = self.smc_funcs['find_fvg'](df)
        buy_sweep, sell_sweep = self.smc_funcs['detect_liquidity_sweep'](df)
        
        in_bull_ob = any(ob['bottom'] <= current_close <= ob['top'] for ob in bull_obs)
        in_bear_ob = any(ob['bottom'] <= current_close <= ob['top'] for ob in bear_obs)
        in_bull_fvg = any(fvg['bottom'] <= current_close <= fvg['top'] for fvg in bull_fvgs)
        in_bear_fvg = any(fvg['bottom'] <= current_close <= fvg['top'] for fvg in bear_fvgs)
        in_buy_ote = self.smc_funcs['is_in_buy_ote'](current_close, df)
        in_sell_ote = self.smc_funcs['is_in_sell_ote'](current_close, df)
        
        in_demand, _ = self.smc_funcs['is_in_demand_zone'](current_close, df)
        in_supply, _ = self.smc_funcs['is_in_supply_zone'](current_close, df)
        sr_levels = self.smc_funcs['get_sr_levels'](df)
        near_support = (sr_levels.get('s1') is not None) and abs(current_close - sr_levels['s1']) < current_atr
        near_resistance = (sr_levels.get('r1') is not None) and abs(current_close - sr_levels['r1']) < current_atr
        
        bos = self.smc_funcs['detect_bos'](df)
        choch = self.smc_funcs['detect_choch'](df)
        bos_buy = bos.get('bos_up', False)
        bos_sell = bos.get('bos_down', False)
        choch_buy = choch.get('choch_bullish', False)
        choch_sell = choch.get('choch_bearish', False)
        
        # Check momentum
        price_move_3bars = abs(df['close'].iloc[-1] - df['close'].iloc[-4]) if len(df) >= 4 else 0
        momentum_up = price_move_3bars > (current_atr * 1.5) and df['close'].iloc[-1] > df['close'].iloc[-4]
        momentum_down = price_move_3bars > (current_atr * 1.5) and df['close'].iloc[-1] < df['close'].iloc[-4]
        
        vol_avg = df['tick_volume'].rolling(20).mean().iloc[-1] if len(df) >= 20 else 0
        vol_spike = df['tick_volume'].iloc[-1] > (vol_avg * 1.5) if vol_avg > 0 else False
        
        # Calculate confluence (number of zones overlapping)
        confluence_count = sum([
            in_bull_ob if ai_direction == "UP" else (in_bear_ob if ai_direction == "DOWN" else False),
            in_bull_fvg if ai_direction == "UP" else (in_bear_fvg if ai_direction == "DOWN" else False),
            in_buy_ote if ai_direction == "UP" else (in_sell_ote if ai_direction == "DOWN" else False),
            buy_sweep if ai_direction == "UP" else (sell_sweep if ai_direction == "DOWN" else False),
            in_demand if ai_direction == "UP" else (in_supply if ai_direction == "DOWN" else False)
        ])
        
        # Detect sideway condition (for BUY: near support, for SELL: near resistance)
        sideway_buy = near_support and structure == "RANGING"
        sideway_sell = near_resistance and structure == "RANGING"
        
        # Evaluate BUY signals
        buy_signals = self._evaluate_buy_signals(
            df, ai_direction, ai_confidence, ai_conf_threshold,
            structure, in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
            in_demand, near_support, bos_buy, choch_buy,
            momentum_up, vol_spike, current_rsi, min_quality, confluence_count, sideway_buy
        )
        
        # Evaluate SELL signals
        sell_signals = self._evaluate_sell_signals(
            df, ai_direction, ai_confidence, ai_conf_threshold,
            structure, in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
            in_supply, near_resistance, bos_sell, choch_sell,
            momentum_down, vol_spike, current_rsi, min_quality, confluence_count, sideway_sell
        )
        
        # Return best signal (highest priority, then highest quality)
        all_signals = buy_signals + sell_signals
        if not all_signals:
            return None
            
        # Sort by priority (lower number = higher priority), then quality
        all_signals.sort(key=lambda x: (x.get('priority', 99), -x.get('quality', 0)))
        
        best_signal = all_signals[0]
        if best_signal.get('quality', 0) >= min_quality:
            # Add price field for compatibility
            current_close = df['close'].iloc[-1]
            best_signal['price'] = current_close
            return best_signal
            
        return None
    
    def _check_resistance_blocking(self, df, entry_price: float, direction: str, atr_multiplier: float = 1.8) -> Tuple[bool, Optional[str]]:
        """
        ตรวจสอบว่า entry price ถูกบล็อคด้วย resistance (สำหรับ BUY) หรือ support (สำหรับ SELL) หรือไม่
        
        Args:
            df: DataFrame with price data
            entry_price: ราคาที่จะเข้า trade
            direction: "BUY" or "SELL"
            atr_multiplier: ระยะห่างจาก S/R ที่ถือว่าใกล้เกินไป (default 1.8 ATR)
            
        Returns:
            Tuple[bool, Optional[str]]: (is_blocked, reason)
        """
        try:
            current_atr = df['atr'].iloc[-1] if 'atr' in df.columns and df['atr'].iloc[-1] > 0 else 1.0
            sr_levels = self.smc_funcs['get_sr_levels'](df)
            threshold_distance = current_atr * atr_multiplier
            
            if direction == "BUY":
                # สำหรับ BUY: ตรวจสอบ resistance levels
                if sr_levels.get('r1') is not None and sr_levels['r1'] > entry_price:
                    dist_to_r1 = sr_levels['r1'] - entry_price
                    if dist_to_r1 <= threshold_distance:
                        return True, f"Resistance R1 at {sr_levels['r1']:.2f} is too close ({dist_to_r1:.2f} points, threshold: {threshold_distance:.2f})"
                
                # ตรวจสอบ R2, R3 ด้วย
                for level_name in ['r2', 'r3']:
                    if sr_levels.get(level_name) is not None and sr_levels[level_name] > entry_price:
                        dist_to_res = sr_levels[level_name] - entry_price
                        if dist_to_res <= threshold_distance * 0.8:  # R2/R3 ใช้ threshold ที่เข้มงวดกว่า
                            return True, f"Resistance {level_name.upper()} at {sr_levels[level_name]:.2f} is too close ({dist_to_res:.2f} points)"
            
            elif direction == "SELL":
                # สำหรับ SELL: ตรวจสอบ support levels
                if sr_levels.get('s1') is not None and sr_levels['s1'] < entry_price:
                    dist_to_s1 = entry_price - sr_levels['s1']
                    if dist_to_s1 <= threshold_distance:
                        return True, f"Support S1 at {sr_levels['s1']:.2f} is too close ({dist_to_s1:.2f} points, threshold: {threshold_distance:.2f})"
                
                # ตรวจสอบ S2, S3 ด้วย
                for level_name in ['s2', 's3']:
                    if sr_levels.get(level_name) is not None and sr_levels[level_name] < entry_price:
                        dist_to_sup = entry_price - sr_levels[level_name]
                        if dist_to_sup <= threshold_distance * 0.8:  # S2/S3 ใช้ threshold ที่เข้มงวดกว่า
                            return True, f"Support {level_name.upper()} at {sr_levels[level_name]:.2f} is too close ({dist_to_sup:.2f} points)"
            
            return False, None
            
        except Exception as e:
            logger.debug(f"Error checking resistance/support blocking: {e}")
            return False, None
    
    def _evaluate_buy_signals(self, df, ai_direction, ai_confidence, ai_threshold,
                            structure, in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
                            in_demand, near_support, bos_buy, choch_buy,
                            momentum_up, vol_spike, rsi, min_quality, confluence_count, sideway_buy) -> List[Dict]:
        """Evaluate all BUY entry conditions"""
        signals = []
        current_close = df['close'].iloc[-1]
        current_atr = df['atr'].iloc[-1] if 'atr' in df.columns and df['atr'].iloc[-1] > 0 else 1.0
        
        # Entry type priority mapping (สอดคล้องกับ gold_smc_ai_bot.py)
        priority_map = {
            'STRUCTURE_BREAK': 1,
            'ORDER_BLOCK': 2,
            'FVG': 2,
            'TREND_FOLLOWING': 3,
            'CONFLUENCE': 3,
            'OTE': 4,
            'LIQUIDITY_SWEEP': 4,
            'MOMENTUM': 5,
            'SIDEWAY': 5,
            'REVERSAL': 5,
            'STANDARD': 5
        }
        
        # Quality thresholds per entry type (ปรับให้สอดคล้องกับ priority)
        # Priority 1-2: min_quality (8)
        # Priority 3: min_quality (8)
        # Priority 4: min_quality + 1 (9)
        # Priority 5: min_quality + 2 (10)
        quality_thresholds = {
            'STRUCTURE_BREAK': min_quality,      # Priority 1: 8 (เพิ่มจาก 7)
            'ORDER_BLOCK': min_quality,           # Priority 2: 8
            'FVG': min_quality,                   # Priority 2: 8
            'TREND_FOLLOWING': min_quality,       # Priority 3: 8
            'CONFLUENCE': min_quality,            # Priority 3: 8
            'OTE': min_quality + 1,               # Priority 4: 9
            'LIQUIDITY_SWEEP': min_quality + 1,   # Priority 4: 9
            'MOMENTUM': min_quality + 2,          # Priority 5: 10 (เพิ่มจาก 9)
            'SIDEWAY': min_quality + 2,           # Priority 5: 10
            'REVERSAL': min_quality + 2,          # Priority 5: 10 (เพิ่มจาก 9)
            'STANDARD': min_quality + 2           # Priority 5: 10
        }
        
        # ⚡ REMOVED: AI_HIGH_CONFIDENCE - ลบออกเพราะทำให้ขาดทุนทุกครั้ง
        
        # 1. STRUCTURE_BREAK (Priority 1) - ⚡ เพิ่มการตรวจสอบ resistance blocking
        if bos_buy or choch_buy:
            # ตรวจสอบ resistance blocking ก่อน - ใช้ threshold ที่เหมาะสมตาม entry type
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("STRUCTURE_BREAK")
            except ImportError:
                blocking_threshold = 1.8  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "BUY", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"🚫 BUY STRUCTURE_BREAK signal REJECTED: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "BUY", structure, in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
                    ai_direction, ai_confidence, in_demand, False, near_support, False,
                    bos_buy, choch_buy, False
                )
                if quality >= quality_thresholds['STRUCTURE_BREAK']:
                    signals.append({
                        'direction': 'BUY',
                        'entry_type': 'STRUCTURE_BREAK',
                        'priority': priority_map['STRUCTURE_BREAK'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': f"Structure Break ({'BOS' if bos_buy else 'CHoCH'})"
                    })
        
        # 2. ORDER_BLOCK (Priority 2) - ⚡ เพิ่ม entry type ใหม่
        if in_bull_ob and ai_direction != "DOWN":
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("ORDER_BLOCK")
            except ImportError:
                blocking_threshold = 1.8  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "BUY", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ BUY ORDER_BLOCK signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "BUY", structure, in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
                    ai_direction, ai_confidence, in_demand, False, near_support, False,
                    bos_buy, choch_buy, False
                )
                if quality >= quality_thresholds['ORDER_BLOCK']:
                    signals.append({
                        'direction': 'BUY',
                        'entry_type': 'ORDER_BLOCK',
                        'priority': priority_map['ORDER_BLOCK'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Order Block Zone"
                    })
        
        # 3. FVG (Priority 2) - ⚡ เพิ่ม entry type ใหม่
        if in_bull_fvg and ai_direction != "DOWN":
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("FVG")
            except ImportError:
                blocking_threshold = 2.0  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "BUY", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ BUY FVG signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "BUY", structure, in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
                    ai_direction, ai_confidence, in_demand, False, near_support, False,
                    bos_buy, choch_buy, False
                )
                if quality >= quality_thresholds['FVG']:
                    signals.append({
                        'direction': 'BUY',
                        'entry_type': 'FVG',
                        'priority': priority_map['FVG'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Fair Value Gap"
                    })
        
        # 4. TREND_FOLLOWING (Priority 3)
        if structure in ["UPTREND", "CHOCH_BULL"] and (in_bull_ob or in_bull_fvg or in_buy_ote):
            # ตรวจสอบ resistance blocking - ใช้ threshold ที่เหมาะสมตาม entry type
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("TREND_FOLLOWING")
            except ImportError:
                blocking_threshold = 2.0  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "BUY", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ BUY TREND_FOLLOWING signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "BUY", structure, in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
                    ai_direction, ai_confidence, in_demand, False, near_support, False,
                    bos_buy, choch_buy, False
                )
                if quality >= quality_thresholds['TREND_FOLLOWING']:
                    signals.append({
                        'direction': 'BUY',
                        'entry_type': 'TREND_FOLLOWING',
                        'priority': priority_map['TREND_FOLLOWING'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': f"Trend Following ({structure})"
                    })
        
        # 5. CONFLUENCE (Priority 3) - ⚡ เพิ่ม entry type ใหม่
        if confluence_count >= 3 and ai_direction == "UP":
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("CONFLUENCE")
            except ImportError:
                blocking_threshold = 2.5  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "BUY", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ BUY CONFLUENCE signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "BUY", structure, in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
                    ai_direction, ai_confidence, in_demand, False, near_support, False,
                    bos_buy, choch_buy, False
                )
                if quality >= quality_thresholds['CONFLUENCE']:
                    signals.append({
                        'direction': 'BUY',
                        'entry_type': 'CONFLUENCE',
                        'priority': priority_map['CONFLUENCE'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': f"Multiple Zones Confluence ({confluence_count} zones)"
                    })
        
        # 6. OTE (Priority 4) - ⚡ เพิ่ม entry type ใหม่
        if in_buy_ote and ai_direction != "DOWN":
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("OTE")
            except ImportError:
                blocking_threshold = 2.0  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "BUY", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ BUY OTE signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "BUY", structure, in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
                    ai_direction, ai_confidence, in_demand, False, near_support, False,
                    bos_buy, choch_buy, False
                )
                if quality >= quality_thresholds['OTE']:
                    signals.append({
                        'direction': 'BUY',
                        'entry_type': 'OTE',
                        'priority': priority_map['OTE'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Optimal Trade Entry Zone"
                    })
        
        # 7. LIQUIDITY_SWEEP (Priority 4) - ⚡ เพิ่ม entry type ใหม่
        if buy_sweep and ai_direction != "DOWN":
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("LIQUIDITY_SWEEP")
            except ImportError:
                blocking_threshold = 2.0  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "BUY", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ BUY LIQUIDITY_SWEEP signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "BUY", structure, in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
                    ai_direction, ai_confidence, in_demand, False, near_support, False,
                    bos_buy, choch_buy, False
                )
                if quality >= quality_thresholds['LIQUIDITY_SWEEP']:
                    signals.append({
                        'direction': 'BUY',
                        'entry_type': 'LIQUIDITY_SWEEP',
                        'priority': priority_map['LIQUIDITY_SWEEP'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "After Liquidity Sweep"
                    })
        
        # 8. MOMENTUM (Priority 5) - ⚡ เพิ่มการตรวจสอบ resistance blocking
        if momentum_up and vol_spike and ai_direction == "UP":
            # ตรวจสอบ resistance blocking - ใช้ threshold ที่เหมาะสมตาม entry type
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("MOMENTUM")
            except ImportError:
                blocking_threshold = 2.0  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "BUY", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ BUY MOMENTUM signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "BUY", structure, in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
                    ai_direction, ai_confidence, in_demand, False, near_support, False,
                    bos_buy, choch_buy, False
                )
                if quality >= quality_thresholds['MOMENTUM']:
                    signals.append({
                        'direction': 'BUY',
                        'entry_type': 'MOMENTUM',
                        'priority': priority_map['MOMENTUM'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Strong Momentum with Volume"
                    })
        
        # 9. SIDEWAY (Priority 5) - ⚡ เพิ่ม entry type ใหม่
        if sideway_buy and ai_direction != "DOWN":
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("SIDEWAY")
            except ImportError:
                blocking_threshold = 2.5  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "BUY", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ BUY SIDEWAY signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "BUY", structure, in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
                    ai_direction, ai_confidence, in_demand, False, near_support, False,
                    bos_buy, choch_buy, False
                )
                if quality >= quality_thresholds['SIDEWAY']:
                    signals.append({
                        'direction': 'BUY',
                        'entry_type': 'SIDEWAY',
                        'priority': priority_map['SIDEWAY'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Sideway Strategy at Support"
                    })
        
        # 10. REVERSAL (Priority 5) - ⚡ เพิ่มการตรวจสอบ resistance blocking (ผ่อนปรนกว่า)
        # REVERSAL BUY = อยู่ที่ support แล้ว, ตรวจสอบ resistance ด้วย threshold ที่ผ่อนปรนกว่า
        if structure in ["DOWNTREND", "CHOCH_BEAR"] and (in_demand or near_support) and ai_direction != "DOWN":
            # ใช้ threshold ที่เหมาะสมตาม entry type
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("REVERSAL")
            except ImportError:
                blocking_threshold = 2.5  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "BUY", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ BUY REVERSAL signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "BUY", structure, in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
                    ai_direction, ai_confidence, in_demand, False, near_support, False,
                    bos_buy, choch_buy, False
                )
                if quality >= quality_thresholds['REVERSAL']:
                    signals.append({
                        'direction': 'BUY',
                        'entry_type': 'REVERSAL',
                        'priority': priority_map['REVERSAL'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Reversal at Support"
                    })
        
        # 11. STANDARD (Priority 5) - ⚡ เพิ่มการตรวจสอบ resistance blocking
        buy_zone = in_bull_ob or in_bull_fvg or in_buy_ote or buy_sweep or in_demand or near_support
        ai_buy = ai_direction == "UP" and ai_confidence >= ai_threshold
        if buy_zone and ai_buy and rsi < self.config.rsi_overbought:
            # ตรวจสอบ resistance blocking - ใช้ threshold ที่เหมาะสมตาม entry type
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("STANDARD")
            except ImportError:
                blocking_threshold = 2.0  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "BUY", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ BUY STANDARD signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "BUY", structure, in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
                    ai_direction, ai_confidence, in_demand, False, near_support, False,
                    bos_buy, choch_buy, False
                )
                if quality >= quality_thresholds['STANDARD']:
                    signals.append({
                        'direction': 'BUY',
                        'entry_type': 'STANDARD',
                        'priority': priority_map['STANDARD'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Standard Entry"
                    })
        
        return signals
    
    def _evaluate_sell_signals(self, df, ai_direction, ai_confidence, ai_threshold,
                              structure, in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
                              in_supply, near_resistance, bos_sell, choch_sell,
                              momentum_down, vol_spike, rsi, min_quality, confluence_count, sideway_sell) -> List[Dict]:
        """Evaluate all SELL entry conditions"""
        signals = []
        current_close = df['close'].iloc[-1]
        
        # Entry type priority mapping (สอดคล้องกับ gold_smc_ai_bot.py)
        priority_map = {
            'STRUCTURE_BREAK': 1,
            'ORDER_BLOCK': 2,
            'FVG': 2,
            'TREND_FOLLOWING': 3,
            'CONFLUENCE': 3,
            'OTE': 4,
            'LIQUIDITY_SWEEP': 4,
            'MOMENTUM': 5,
            'SIDEWAY': 5,
            'REVERSAL': 5,
            'STANDARD': 5
        }
        
        # Quality thresholds per entry type (ปรับให้สอดคล้องกับ priority)
        # Priority 1-2: min_quality (8)
        # Priority 3: min_quality (8)
        # Priority 4: min_quality + 1 (9)
        # Priority 5: min_quality + 2 (10)
        quality_thresholds = {
            'STRUCTURE_BREAK': min_quality,      # Priority 1: 8
            'ORDER_BLOCK': min_quality,           # Priority 2: 8
            'FVG': min_quality,                   # Priority 2: 8
            'TREND_FOLLOWING': min_quality,       # Priority 3: 8
            'CONFLUENCE': min_quality,            # Priority 3: 8
            'OTE': min_quality + 1,               # Priority 4: 9
            'LIQUIDITY_SWEEP': min_quality + 1,   # Priority 4: 9
            'MOMENTUM': min_quality + 2,          # Priority 5: 10
            'SIDEWAY': min_quality + 2,           # Priority 5: 10
            'REVERSAL': min_quality + 2,          # Priority 5: 10
            'STANDARD': min_quality + 2           # Priority 5: 10
        }
        
        # ⚡ REMOVED: AI_HIGH_CONFIDENCE - ลบออกเพราะทำให้ขาดทุนทุกครั้ง
        
        # 1. STRUCTURE_BREAK (Priority 1) - ⚡ เพิ่มการตรวจสอบ support blocking
        if bos_sell or choch_sell:
            # ตรวจสอบ support blocking ก่อน - ใช้ threshold ที่เหมาะสมตาม entry type
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("STRUCTURE_BREAK")
            except ImportError:
                blocking_threshold = 1.8  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "SELL", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"🚫 SELL STRUCTURE_BREAK signal REJECTED: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "SELL", structure, in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
                    ai_direction, ai_confidence, False, in_supply, False, near_resistance,
                    bos_sell, choch_sell, False
                )
                if quality >= quality_thresholds['STRUCTURE_BREAK']:
                    signals.append({
                        'direction': 'SELL',
                        'entry_type': 'STRUCTURE_BREAK',
                        'priority': priority_map['STRUCTURE_BREAK'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': f"Structure Break ({'BOS' if bos_sell else 'CHoCH'})"
                    })
        
        # 2. ORDER_BLOCK (Priority 2) - ⚡ เพิ่ม entry type ใหม่
        if in_bear_ob and ai_direction != "UP":
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("ORDER_BLOCK")
            except ImportError:
                blocking_threshold = 1.8  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "SELL", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ SELL ORDER_BLOCK signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "SELL", structure, in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
                    ai_direction, ai_confidence, False, in_supply, False, near_resistance,
                    bos_sell, choch_sell, False
                )
                if quality >= quality_thresholds['ORDER_BLOCK']:
                    signals.append({
                        'direction': 'SELL',
                        'entry_type': 'ORDER_BLOCK',
                        'priority': priority_map['ORDER_BLOCK'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Order Block Zone"
                    })
        
        # 3. FVG (Priority 2) - ⚡ เพิ่ม entry type ใหม่
        if in_bear_fvg and ai_direction != "UP":
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("FVG")
            except ImportError:
                blocking_threshold = 2.0  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "SELL", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ SELL FVG signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "SELL", structure, in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
                    ai_direction, ai_confidence, False, in_supply, False, near_resistance,
                    bos_sell, choch_sell, False
                )
                if quality >= quality_thresholds['FVG']:
                    signals.append({
                        'direction': 'SELL',
                        'entry_type': 'FVG',
                        'priority': priority_map['FVG'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Fair Value Gap"
                    })
        
        # 4. TREND_FOLLOWING (Priority 3) - ⚡ เพิ่มการตรวจสอบ support blocking
        if structure in ["DOWNTREND", "CHOCH_BEAR"] and (in_bear_ob or in_bear_fvg or in_sell_ote):
            current_close = df['close'].iloc[-1]
            # ตรวจสอบ support blocking - ใช้ threshold ที่เหมาะสมตาม entry type
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("TREND_FOLLOWING")
            except ImportError:
                blocking_threshold = 2.0  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "SELL", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ SELL TREND_FOLLOWING signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "SELL", structure, in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
                    ai_direction, ai_confidence, False, in_supply, False, near_resistance,
                    bos_sell, choch_sell, False
                )
                if quality >= quality_thresholds['TREND_FOLLOWING']:
                    signals.append({
                        'direction': 'SELL',
                        'entry_type': 'TREND_FOLLOWING',
                        'priority': priority_map['TREND_FOLLOWING'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': f"Trend Following ({structure})"
                    })
        
        # 5. CONFLUENCE (Priority 3) - ⚡ เพิ่ม entry type ใหม่
        if confluence_count >= 3 and ai_direction == "DOWN":
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("CONFLUENCE")
            except ImportError:
                blocking_threshold = 2.5  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "SELL", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ SELL CONFLUENCE signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "SELL", structure, in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
                    ai_direction, ai_confidence, False, in_supply, False, near_resistance,
                    bos_sell, choch_sell, False
                )
                if quality >= quality_thresholds['CONFLUENCE']:
                    signals.append({
                        'direction': 'SELL',
                        'entry_type': 'CONFLUENCE',
                        'priority': priority_map['CONFLUENCE'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': f"Multiple Zones Confluence ({confluence_count} zones)"
                    })
        
        # 6. OTE (Priority 4) - ⚡ เพิ่ม entry type ใหม่
        if in_sell_ote and ai_direction != "UP":
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("OTE")
            except ImportError:
                blocking_threshold = 2.0  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "SELL", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ SELL OTE signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "SELL", structure, in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
                    ai_direction, ai_confidence, False, in_supply, False, near_resistance,
                    bos_sell, choch_sell, False
                )
                if quality >= quality_thresholds['OTE']:
                    signals.append({
                        'direction': 'SELL',
                        'entry_type': 'OTE',
                        'priority': priority_map['OTE'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Optimal Trade Entry Zone"
                    })
        
        # 7. LIQUIDITY_SWEEP (Priority 4) - ⚡ เพิ่ม entry type ใหม่
        if sell_sweep and ai_direction != "UP":
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("LIQUIDITY_SWEEP")
            except ImportError:
                blocking_threshold = 2.0  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "SELL", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ SELL LIQUIDITY_SWEEP signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "SELL", structure, in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
                    ai_direction, ai_confidence, False, in_supply, False, near_resistance,
                    bos_sell, choch_sell, False
                )
                if quality >= quality_thresholds['LIQUIDITY_SWEEP']:
                    signals.append({
                        'direction': 'SELL',
                        'entry_type': 'LIQUIDITY_SWEEP',
                        'priority': priority_map['LIQUIDITY_SWEEP'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "After Liquidity Sweep"
                    })
        
        # 8. MOMENTUM (Priority 5) - ⚡ เพิ่มการตรวจสอบ support blocking
        if momentum_down and vol_spike and ai_direction == "DOWN":
            current_close = df['close'].iloc[-1]
            # ตรวจสอบ support blocking - ใช้ threshold ที่เหมาะสมตาม entry type
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("MOMENTUM")
            except ImportError:
                blocking_threshold = 2.0  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "SELL", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ SELL MOMENTUM signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "SELL", structure, in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
                    ai_direction, ai_confidence, False, in_supply, False, near_resistance,
                    bos_sell, choch_sell, False
                )
                if quality >= quality_thresholds['MOMENTUM']:
                    signals.append({
                        'direction': 'SELL',
                        'entry_type': 'MOMENTUM',
                        'priority': priority_map['MOMENTUM'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Strong Momentum with Volume"
                    })
        
        # 9. SIDEWAY (Priority 5) - ⚡ เพิ่ม entry type ใหม่
        if sideway_sell and ai_direction != "UP":
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("SIDEWAY")
            except ImportError:
                blocking_threshold = 2.5  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "SELL", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ SELL SIDEWAY signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "SELL", structure, in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
                    ai_direction, ai_confidence, False, in_supply, False, near_resistance,
                    bos_sell, choch_sell, False
                )
                if quality >= quality_thresholds['SIDEWAY']:
                    signals.append({
                        'direction': 'SELL',
                        'entry_type': 'SIDEWAY',
                        'priority': priority_map['SIDEWAY'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Sideway Strategy at Resistance"
                    })
        
        # 10. REVERSAL (Priority 5) - ⚡ เพิ่มการตรวจสอบ support blocking (ผ่อนปรนกว่า)
        # REVERSAL SELL = อยู่ที่ resistance แล้ว, ตรวจสอบ support ด้วย threshold ที่ผ่อนปรนกว่า
        if structure in ["UPTREND", "CHOCH_BULL"] and (in_supply or near_resistance) and ai_direction != "UP":
            current_close = df['close'].iloc[-1]
            # ใช้ threshold ที่เหมาะสมตาม entry type
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("REVERSAL")
            except ImportError:
                blocking_threshold = 2.5  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "SELL", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ SELL REVERSAL signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "SELL", structure, in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
                    ai_direction, ai_confidence, False, in_supply, False, near_resistance,
                    bos_sell, choch_sell, False
                )
                if quality >= quality_thresholds['REVERSAL']:
                    signals.append({
                        'direction': 'SELL',
                        'entry_type': 'REVERSAL',
                        'priority': priority_map['REVERSAL'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Reversal at Resistance"
                    })
        
        # 11. STANDARD (Priority 5) - ⚡ เพิ่มการตรวจสอบ support blocking
        sell_zone = in_bear_ob or in_bear_fvg or in_sell_ote or sell_sweep or in_supply or near_resistance
        ai_sell = ai_direction == "DOWN" and ai_confidence >= ai_threshold
        if sell_zone and ai_sell and rsi > self.config.rsi_oversold:
            current_close = df['close'].iloc[-1]
            # ตรวจสอบ support blocking - ใช้ threshold ที่เหมาะสมตาม entry type
            try:
                from gold_smc_ai_bot import get_blocking_threshold
                blocking_threshold = get_blocking_threshold("STANDARD")
            except ImportError:
                blocking_threshold = 2.0  # fallback
            is_blocked, block_reason = self._check_resistance_blocking(df, current_close, "SELL", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"⚠️ SELL STANDARD signal filtered: {block_reason}")
            else:
                quality = self._calculate_quality_score(
                    df, "SELL", structure, in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
                    ai_direction, ai_confidence, False, in_supply, False, near_resistance,
                    bos_sell, choch_sell, False
                )
                if quality >= quality_thresholds['STANDARD']:
                    signals.append({
                        'direction': 'SELL',
                        'entry_type': 'STANDARD',
                        'priority': priority_map['STANDARD'],
                        'quality': quality,
                        'ai_direction': ai_direction,
                        'ai_confidence': ai_confidence,
                        'reason': "Standard Entry"
                    })
        
        return signals
    
    def _calculate_quality_score(self, df, direction, structure, in_ob, in_fvg, in_ote, sweep,
                                 ai_direction, ai_confidence, in_demand, in_supply,
                                 near_support, near_resistance, bos_signal, choch_signal, tv_aligned) -> int:
        """Calculate weighted quality score"""
        # Import the improved quality score function
        try:
            from gold_smc_ai_bot import calculate_quality_score_improved
            return calculate_quality_score_improved(
                df, direction, structure, in_ob, in_fvg, in_ote, sweep,
                ai_direction, ai_confidence, in_demand, in_supply,
                near_support, near_resistance, bos_signal, choch_signal, tv_aligned
            )
        except ImportError:
            # Fallback to original function
            try:
                from gold_smc_ai_bot import calculate_quality_score
                return calculate_quality_score(
                    df, direction, structure, in_ob, in_fvg, in_ote, sweep,
                    ai_direction, ai_confidence, in_demand, in_supply,
                    near_support, near_resistance, bos_signal, choch_signal, tv_aligned
                )
            except ImportError:
                logger.error("Cannot import quality score function")
                return 0

