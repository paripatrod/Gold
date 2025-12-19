"""
AI-SMC Integration Module
=========================
Better integration between AI predictions and SMC indicators:
- AI-SMC confluence scoring
- AI confidence as weight for SMC signals
- SMC zones as filter for AI predictions
- AI prediction validation with SMC structure
"""

import logging
from typing import Dict, Optional, Tuple
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Lazy imports
def _get_smc_indicators():
    try:
        from smc_indicators import (
            find_order_blocks, find_fvg, is_in_buy_ote, is_in_sell_ote,
            get_sr_levels, detect_bos, detect_choch, get_market_structure,
            find_swing_points
        )
        return {
            'find_order_blocks': find_order_blocks,
            'find_fvg': find_fvg,
            'is_in_buy_ote': is_in_buy_ote,
            'is_in_sell_ote': is_in_sell_ote,
            'get_sr_levels': get_sr_levels,
            'detect_bos': detect_bos,
            'detect_choch': detect_choch,
            'get_market_structure': get_market_structure,
            'find_swing_points': find_swing_points
        }
    except ImportError:
        logger.error("Cannot import SMC indicators")
        return None


class AISMConfluence:
    """
    AI-SMC Confluence Engine
    
    Combines AI predictions with SMC indicators for better signal quality
    """
    
    def __init__(self):
        self.smc_funcs = _get_smc_indicators()
    
    def calculate_confluence_score(self, df: pd.DataFrame, ai_direction: str, 
                                  ai_confidence: float) -> Dict:
        """
        Calculate AI-SMC confluence score
        
        Returns:
            Dict with confluence score, validation, and weighted signals
        """
        if self.smc_funcs is None:
            return {
                'confluence_score': 0.0,
                'is_validated': False,
                'weighted_ai_confidence': ai_confidence,
                'smc_alignment': 0.0,
                'zone_filter_passed': True
            }
        
        try:
            current_close = df['close'].iloc[-1]
            
            # Get SMC indicators
            swing_high, swing_low = self.smc_funcs['find_swing_points'](df)
            structure = self.smc_funcs['get_market_structure'](df, swing_high, swing_low)
            bull_obs, bear_obs = self.smc_funcs['find_order_blocks'](df)
            bull_fvgs, bear_fvgs = self.smc_funcs['find_fvg'](df)
            sr_levels = self.smc_funcs['get_sr_levels'](df)
            bos = self.smc_funcs['detect_bos'](df)
            choch = self.smc_funcs['detect_choch'](df)
            
            # Check zone alignment
            in_bull_ob = any(ob['bottom'] <= current_close <= ob['top'] for ob in bull_obs)
            in_bear_ob = any(ob['bottom'] <= current_close <= ob['top'] for ob in bear_obs)
            in_bull_fvg = any(fvg['bottom'] <= current_close <= fvg['top'] for fvg in bull_fvgs)
            in_bear_fvg = any(fvg['bottom'] <= current_close <= fvg['top'] for fvg in bear_fvgs)
            in_buy_ote = self.smc_funcs['is_in_buy_ote'](current_close, df)
            in_sell_ote = self.smc_funcs['is_in_sell_ote'](current_close, df)
            
            # Structure alignment
            structure_aligned = False
            if ai_direction == "UP":
                structure_aligned = structure in ["UPTREND", "CHOCH_BULL", "BOS_UP"] or bos.get('bos_up', False) or choch.get('choch_bullish', False)
            elif ai_direction == "DOWN":
                structure_aligned = structure in ["DOWNTREND", "CHOCH_BEAR", "BOS_DOWN"] or bos.get('bos_down', False) or choch.get('choch_bearish', False)
            
            # Zone alignment
            zone_aligned = False
            if ai_direction == "UP":
                zone_aligned = in_bull_ob or in_bull_fvg or in_buy_ote
            elif ai_direction == "DOWN":
                zone_aligned = in_bear_ob or in_bear_fvg or in_sell_ote
            
            # SMC alignment score (0-1)
            smc_alignment = 0.0
            if structure_aligned:
                smc_alignment += 0.5
            if zone_aligned:
                smc_alignment += 0.3
            if (ai_direction == "UP" and bos.get('bos_up', False)) or \
               (ai_direction == "DOWN" and bos.get('bos_down', False)):
                smc_alignment += 0.2
            
            # Zone filter: AI predictions should align with zones
            zone_filter_passed = True
            if ai_confidence < 0.80:  # Lower confidence requires zone alignment
                zone_filter_passed = zone_aligned
            
            # Confluence score: AI confidence weighted by SMC alignment
            confluence_score = ai_confidence * (0.7 + smc_alignment * 0.3)
            
            # Validation: AI prediction is validated by SMC
            is_validated = structure_aligned and zone_aligned and ai_confidence >= 0.60
            
            # Weighted AI confidence: Boost if SMC aligns, reduce if conflicts
            if smc_alignment >= 0.7:
                weighted_ai_confidence = min(1.0, ai_confidence * 1.1)  # Boost 10%
            elif smc_alignment >= 0.4:
                weighted_ai_confidence = ai_confidence  # No change
            else:
                weighted_ai_confidence = ai_confidence * 0.9  # Reduce 10%
            
            return {
                'confluence_score': confluence_score,
                'is_validated': is_validated,
                'weighted_ai_confidence': weighted_ai_confidence,
                'smc_alignment': smc_alignment,
                'zone_filter_passed': zone_filter_passed,
                'structure_aligned': structure_aligned,
                'zone_aligned': zone_aligned
            }
        
        except Exception as e:
            logger.error(f"Error calculating AI-SMC confluence: {e}", exc_info=True)
            return {
                'confluence_score': ai_confidence,
                'is_validated': False,
                'weighted_ai_confidence': ai_confidence,
                'smc_alignment': 0.0,
                'zone_filter_passed': True
            }
    
    def validate_ai_prediction(self, df: pd.DataFrame, ai_direction: str, 
                               ai_confidence: float) -> Tuple[bool, str]:
        """
        Validate AI prediction using SMC structure
        
        Returns:
            Tuple of (is_valid, reason)
        """
        if self.smc_funcs is None:
            return True, "SMC indicators not available"
        
        try:
            confluence = self.calculate_confluence_score(df, ai_direction, ai_confidence)
            
            # High confidence predictions (>85%) can override SMC
            if ai_confidence >= 0.85:
                return True, "High AI confidence overrides SMC"
            
            # Medium confidence (60-85%) requires SMC alignment
            if 0.60 <= ai_confidence < 0.85:
                if confluence['structure_aligned'] and confluence['zone_aligned']:
                    return True, "AI validated by SMC structure and zones"
                elif confluence['structure_aligned']:
                    return True, "AI validated by SMC structure"
                else:
                    return False, "AI not validated by SMC structure"
            
            # Low confidence (<60%) requires strong SMC alignment
            if ai_confidence < 0.60:
                if confluence['smc_alignment'] >= 0.8:
                    return True, "Strong SMC alignment compensates for low AI confidence"
                else:
                    return False, "Low AI confidence without SMC support"
            
            return True, "Validation passed"
        
        except Exception as e:
            logger.error(f"Error validating AI prediction: {e}", exc_info=True)
            return True, "Validation error"
    
    def apply_zone_filter(self, df: pd.DataFrame, ai_direction: str, 
                         ai_confidence: float) -> bool:
        """
        Apply SMC zone filter to AI predictions
        
        Low confidence predictions must be in SMC zones
        Also checks for resistance/support blocking
        """
        if self.smc_funcs is None:
            return True
        
        try:
            current_close = df['close'].iloc[-1]
            current_atr = df['atr'].iloc[-1] if 'atr' in df.columns and df['atr'].iloc[-1] > 0 else 1.0
            
            # ⚡ ตรวจสอบ resistance/support blocking ก่อน
            # สำหรับ AI predictions ที่จะถูกใช้ในการเข้า trade
            try:
                from gold_smc_ai_bot import check_resistance_blocking
                # ใช้ threshold 2.0 ATR สำหรับ zone filter (ปานกลาง)
                is_blocked, block_reason = check_resistance_blocking(df, current_close, ai_direction, atr_multiplier=2.0)
                if is_blocked:
                    logger.debug(f"AI prediction ({ai_direction}) blocked by zone filter: {block_reason}")
                    return False
            except ImportError:
                # ถ้าไม่สามารถ import ได้ ให้ข้ามไป (fallback)
                logger.debug("Cannot import check_resistance_blocking, skipping blocking check in zone filter")
            
            # Get zones
            bull_obs, bear_obs = self.smc_funcs['find_order_blocks'](df)
            bull_fvgs, bear_fvgs = self.smc_funcs['find_fvg'](df)
            
            in_bull_ob = any(ob['bottom'] <= current_close <= ob['top'] for ob in bull_obs)
            in_bear_ob = any(ob['bottom'] <= current_close <= ob['top'] for ob in bear_obs)
            in_bull_fvg = any(fvg['bottom'] <= current_close <= fvg['top'] for fvg in bull_fvgs)
            in_bear_fvg = any(fvg['bottom'] <= current_close <= fvg['top'] for fvg in bear_fvgs)
            in_buy_ote = self.smc_funcs['is_in_buy_ote'](current_close, df)
            in_sell_ote = self.smc_funcs['is_in_sell_ote'](current_close, df)
            
            # High confidence (>80%) doesn't need zone filter
            if ai_confidence >= 0.80:
                return True
            
            # Medium confidence (60-80%) needs at least one zone
            if 0.60 <= ai_confidence < 0.80:
                if ai_direction == "UP":
                    return in_bull_ob or in_bull_fvg or in_buy_ote
                elif ai_direction == "DOWN":
                    return in_bear_ob or in_bear_fvg or in_sell_ote
            
            # Low confidence (<60%) needs multiple zones
            if ai_confidence < 0.60:
                zone_count = 0
                if ai_direction == "UP":
                    zone_count = sum([in_bull_ob, in_bull_fvg, in_buy_ote])
                elif ai_direction == "DOWN":
                    zone_count = sum([in_bear_ob, in_bear_fvg, in_sell_ote])
                return zone_count >= 2
            
            return True
        
        except Exception as e:
            logger.error(f"Error applying zone filter: {e}", exc_info=True)
            return True

