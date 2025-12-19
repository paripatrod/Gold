"""
Gold SMC AI Trading Bot v9.0 - ULTIMATE AI ARSENAL
====================================================
🧠 7-Model AI Ensemble:
   - LSTM (Long Short-Term Memory)
   - GRU (Gated Recurrent Unit)
   - Random Forest (Machine Learning)
   - Transformer (Attention Mechanism)
   - CNN-LSTM Hybrid (Pattern + Sequence)
   - XGBoost (Gradient Boosting)
   - LightGBM (Fast Gradient Boosting)
   
🎮 Reinforcement Learning: DQN Agent
📊 Multi-Timeframe Analysis: M1, M5, M15, H1, H4
📰 Sentiment Analysis: Gold News & Keywords
🛡️ Advanced Risk Management

สำหรับบัญชีจริง - Leverage 1:3000

วิธีใช้:
1. pip install -r requirements.txt
2. เปิด MT5 และ Login
3. รัน: py -3.12 gold_smc_ai_bot.py
"""

import sys
import os

# Suppress TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # FATAL
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import logging
import warnings
# Suppress Python warnings
warnings.filterwarnings('ignore')
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import io

# Force UTF-8 encoding for Windows Console
# ===== SUBPROCESS PATCH FOR WINDOWS =====
import subprocess
# Monkey patch subprocess.Popen to avoid UnicodeDecodeError in libraries (like TF/XGBoost)
_original_Popen = subprocess.Popen

class SafePopen(_original_Popen):
    def __init__(self, *args, **kwargs):
        # Only affect text mode
        if kwargs.get('text') or kwargs.get('universal_newlines'):
            # Ensure we don't crash on decoding errors (e.g. from foreign characters or binary data)
            if 'errors' not in kwargs:
                kwargs['errors'] = 'replace'
            # Optional: Force UTF-8 if you suspect libs are outputting UTF-8 but Windows defaults to cp1252
            if 'encoding' not in kwargs:
                kwargs['encoding'] = 'utf-8'
        super().__init__(*args, **kwargs)

subprocess.Popen = SafePopen

if sys.platform.startswith('win'):
    # Fix console coding
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
import time
import threading
try:
    import ta
    TA_AVAILABLE = True
except ImportError:
    TA_AVAILABLE = False
    # Lightweight shim so imports don't crash in minimal environments/tests
    class _DummyTA:
        pass
    ta = _DummyTA()
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict
import json
import requests
from pathlib import Path
import time as time_module

# ปิด warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Suppress TensorFlow "Object was never used" warning
try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    # Hack to suppress TensorArray warning in newer TF versions
    from tensorflow.python.util import module_wrapper as _module_wrapper
    from tensorflow.python.util import tf_should_use
    _module_wrapper._TF_MODULE_WRAPPER_INSTANCE_MAP.clear()
    def _no_op(*args, **kwargs): pass
    tf_should_use._add_should_use_warning = _no_op
except:
    pass

# Stronger Hack for TF TensorArray warnings
try:
    from tensorflow.python.util import tf_should_use
    def _no_op(*args, **kwargs): pass
    # Patch all possible emitters
    if hasattr(tf_should_use, '_add_should_use_warning'):
        tf_should_use._add_should_use_warning = _no_op
    # Occasionally it's in the 'wrapped' decorator itself
    def _dummy_wrapped(fn):
        def _wrapper(*args, **kwargs):
            return fn(*args, **kwargs)
        return _wrapper
    # If possible, replace the decorator logic (requires deeper access, usually _add_should_use_warning is enough)
    
    # Also suppress tensor_array_ops specific warnings if accessible
    from tensorflow.python.ops import tensor_array_ops
    # Usually the warning comes from __del__ or when the object is garbage collected without use.
    # We can't easily patch the class method in C++ based TF, but suppressing via Logging is key.
    logging.getLogger('tensorflow').setLevel(logging.FATAL)
except:
    pass

# ===== COLORS FOR BEAUTIFUL UI =====
try:
    from colorama import init, Fore, Back, Style
    init()
    COLORS_AVAILABLE = True
except ImportError:
    COLORS_AVAILABLE = False
    # Fallback - no colors
    class Fore:
        RED = GREEN = YELLOW = BLUE = MAGENTA = CYAN = WHITE = RESET = ""
        LIGHTRED_EX = LIGHTGREEN_EX = LIGHTYELLOW_EX = LIGHTBLUE_EX = ""
        LIGHTMAGENTA_EX = LIGHTCYAN_EX = LIGHTWHITE_EX = ""
    class Back:
        RED = GREEN = YELLOW = BLUE = MAGENTA = CYAN = WHITE = RESET = ""
    class Style:
        BRIGHT = DIM = RESET_ALL = ""

# ลอง import TensorFlow
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Input, Concatenate, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.ensemble import RandomForestClassifier
    DEEP_LEARNING_AVAILABLE = True
    tf.get_logger().setLevel('ERROR')
except ImportError:
    DEEP_LEARNING_AVAILABLE = False
    print("⚠️ TensorFlow not installed. Running without AI prediction.")
    print("   To enable AI: pip install tensorflow scikit-learn")

# Try import XGBoost/LightGBM
try:
    import xgboost as xgb
    import lightgbm as lgb
    BOOST_AVAILABLE = True
except ImportError:
    BOOST_AVAILABLE = False
    print("⚠️ XGBoost/LightGBM not installed. Running without boosting models.")

# Try import Advanced AI Models (only what we use)
# Advanced AI models module removed - using UltraAIPredictor instead
ADVANCED_AI_AVAILABLE = False

# Try import Ultra AI Predictor (State-of-the-Art)
ULTRA_AI_AVAILABLE = False
try:
    from ultra_ai_predictor import UltraAIPredictor
    ULTRA_AI_AVAILABLE = True
    print("🚀 Ultra AI Predictor loaded! (XGBoost, LightGBM, CatBoost, TCN, MetaLearner, Prophet)")
except ImportError as e:
    print(f"⚠️ Ultra AI not loaded: {e}")

# ===== ADVANCED AI v2.0 - DISABLED =====
# N-BEATS, Mamba, Informer, Bayesian disabled in ultra_ai_predictor
# Using XGBoost + LightGBM + TCN instead (faster, more accurate)
ADVANCED_V2_AVAILABLE = False

# Advanced Features module removed - features integrated into UltraAIPredictor
ADVANCED_FEATURES_AVAILABLE = False

# Advanced Risk Management module removed - using built-in risk management instead
ADVANCED_RISK_AVAILABLE = False

# ตั้งค่า Logging ก่อน (เพื่อใช้ logger ใน try-except blocks)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Import new improved modules
try:
    from entry_evaluator import EntrySignalEvaluator
    ENTRY_EVALUATOR_AVAILABLE = True
except ImportError:
    ENTRY_EVALUATOR_AVAILABLE = False
    logger.warning("EntrySignalEvaluator not available, using legacy signal generation")

try:
    from position_manager import calculate_dynamic_sl_tp, manage_trailing_stop_improved
    POSITION_MANAGER_AVAILABLE = True
except ImportError:
    POSITION_MANAGER_AVAILABLE = False
    logger.warning("PositionManager not available, using legacy SL/TP calculation")

try:
    from ai_smc_integration import AISMConfluence
    AI_SMC_INTEGRATION_AVAILABLE = True
except ImportError:
    AI_SMC_INTEGRATION_AVAILABLE = False
    logger.warning("AISMConfluence not available, using legacy AI-SMC integration")

try:
    from entry_queue import EntryQueueManager
    ENTRY_QUEUE_AVAILABLE = True
except ImportError:
    ENTRY_QUEUE_AVAILABLE = False
    EntryQueueManager = None
    logger.warning("EntryQueueManager not available, using direct trade execution")

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Candle cache to reduce MT5 I/O burst in tight loops
_CANDLE_CACHE = {}
_CACHE_TTL_SECONDS = 0.5

# Utility functions (moved from inside Config class)
def get_premium_discount_zone(df, lookback=50):
    pd_high = df['high'].rolling(lookback).max().iloc[-1]
    pd_low = df['low'].rolling(lookback).min().iloc[-1]
    pd_mid = (pd_high + pd_low) / 2
    close = df['close'].iloc[-1]
    if close > pd_mid:
        return "PREMIUM"
    elif close < pd_mid:
        return "DISCOUNT"
    return "MID"

def get_ote_zone_str(df, lookback=50):
    pd_high = df['high'].rolling(lookback).max().iloc[-1]
    pd_low = df['low'].rolling(lookback).min().iloc[-1]
    pd_mid = (pd_high + pd_low) / 2
    ote_upper = pd_mid + (pd_high - pd_mid) * 0.618
    ote_lower = pd_mid - (pd_mid - pd_low) * 0.618
    close = df['close'].iloc[-1]
    if close > ote_upper:
        return "SELL OTE"
    elif close < ote_lower:
        return "BUY OTE"
    return "OUTSIDE OTE"

def detect_order_blocks_util(df, lookback=30):
    bull_obs = []
    bear_obs = []
    highs = df['high'].rolling(lookback)
    lows = df['low'].rolling(lookback)
    for i in range(lookback, len(df)):
        if df['close'].iloc[i] > highs.max().iloc[i-lookback]:
            bull_obs.append(i)
        if df['close'].iloc[i] < lows.min().iloc[i-lookback]:
            bear_obs.append(i)
    return {'bull': bull_obs, 'bear': bear_obs}

def detect_fvg_util(df, lookback=20):
    bull_fvg = []
    bear_fvg = []
    for i in range(2, len(df)):
        if df['low'].iloc[i] > df['high'].iloc[i-2]:
            bull_fvg.append(i)
        if df['high'].iloc[i] < df['low'].iloc[i-2]:
            bear_fvg.append(i)
    return {'bull': bull_fvg, 'bear': bear_fvg}

def detect_market_regime(df):
    adx = df['adx'].iloc[-1] if 'adx' in df.columns else 0
    bb_width = df['bb_width'].iloc[-1] if 'bb_width' in df.columns else 0
    if adx < 20 and bb_width < 0.01:
        return "SIDEWAY"
    elif adx > 25:
        return "TREND"
    elif bb_width > 0.02:
        return "BREAKOUT"
    return "UNKNOWN"


@dataclass
class Config:
    # Symbols & Timeframe
    symbols: List[str] = field(default_factory=lambda: ["XAUUSD.iux"])  # ⚡ เทรดทองคำคู่เดียว เน้นๆ!
    symbol: Optional[str] = None  # Primary symbol (synced to first entry)
    timeframe: int = mt5.TIMEFRAME_M5  # ⚡ TF 5 นาที!
    
    # Check Interval (วินาที)
    check_interval: int = 1  # Check ทุกวินาที
    
    # SMC Settings
    pivot_left_bars: int = 3
    pivot_right_bars: int = 3
    
    # Order Block Settings
    ob_lookback: int = 50
    ob_max_age: int = 100
    
    # FVG Settings
    fvg_min_size: float = 0.5
    fvg_lookback: int = 30
    
    # Fibonacci OTE
    fib_lookback: int = 50
    ote_low: float = 0.618
    ote_high: float = 0.786
    
    # ATR & Risk
    atr_length: int = 14
    atr_sl_multiplier: float = 1.2
    atr_tp_multiplier: float = 2.0
    
    # Volume Filter
    volume_sma_length: int = 20
    volume_multiplier: float = 0.8
    
    # RSI Filter
    rsi_length: int = 14
    rsi_overbought: int = 70  # ⚡ เข้มงวดขึ้นจาก 75 เป็น 70 เพื่อเพิ่มความแม่นยำ
    rsi_oversold: int = 30  # ⚡ เข้มงวดขึ้นจาก 25 เป็น 30 เพื่อเพิ่มความแม่นยำ
    
    # Quality Score
    min_quality_score: int = 8  # ⚡ ปรับเป็น 8 (ไม่ใช้ AI prediction เป็นสัญญาณเข้า)
    
    # AI Settings
    ai_confidence_threshold: float = 0.75  # ⚡ เพิ่มเป็น 75% เพื่อเพิ่มความแม่นยำ (เน้นคุณภาพมากกว่าปริมาณ)
    lstm_lookback: int = 120
    lstm_epochs: int = 10  # ⚡ Reduced - XGBoost/LightGBM are primary models now
    
    # ===== 🔴 RISK MANAGEMENT FOR LIVE TRADING =====
    
    # Dynamic Lot Size (คำนวณตาม Balance)
    use_dynamic_lot: bool = True
    risk_per_trade_percent: float = 1.0  # ⚡ Risk 1% ต่อไม้ (ปลอดภัย)
    min_lot_size: float = 0.01
    max_lot_size: float = 0.05  # ⚡ จำกัดไม่เกิน 0.05 lot
    min_risk_reward: float = 0.0  # Disable RR gate (user prefers no block)
    
    # Fixed Lot (ถ้าไม่ใช้ Dynamic)
    lot_size: float = 0.01
    max_trades: int = 2  # ⚡ จำกัดจำนวนเทรดสูงสุด 2 ไม้
    
    # Daily Loss Limit
    use_daily_loss_limit: bool = False  # ⚡ ปิด Daily Loss Limit
    max_daily_loss_percent: float = 5.0  # ⚡ หยุดเทรดถ้าขาดทุน 5% ต่อวัน
    
    # Maximum Drawdown Protection
    use_max_drawdown: bool = False  # ⚡ ปิด Maximum Drawdown Protection
    max_drawdown_percent: float = 15.0  # ⚡ หยุดถ้า Drawdown เกิน 15%
    cooldown_after_equity_dd_percent: float = 0.0  # Disabled cooldown
    cooldown_minutes_after_loss: int = 0  # Disabled cooldown
    max_consecutive_losses: int = 0  # Disable streak gate
    daily_trade_limit: int = 0  # Disable daily cap
    
    # Balance Protection
    min_balance_to_trade: float = 5.0  # ⚡ หยุดถ้า Balance ต่ำกว่า $10
    
    # Spread Filter
    use_spread_filter: bool = True
    max_spread_points: float = 50.0  # ⚡ ไม่เทรดถ้า Spread > 50 points
    
    # Session Times (UTC)
    asian_start: int = 0
    asian_end: int = 8
    london_start: int = 8
    london_end: int = 16
    ny_start: int = 13
    ny_end: int = 21
    
    # Cooldown
    signal_cooldown_seconds: int = 0  # ⚡ ปิด Cooldown (0 วินาที)
    
    # Background Mode
    dashboard_interval: int = 1
    check_interval: int = 1  # ⚡ Check every 1 second
    metrics_push_minutes: int = 15  # Send health snapshot every N minutes
    
    # Trailing Stop
    use_trailing_stop: bool = True
    trailing_stop_pips: int = 300  # ⚡ Trailing Stop 300 points (30 pips)
    trailing_start_pips: float = 100  # ⚡ Start trailing after 100 points (10 pips)
    trailing_step_pips: float = 50 # ⚡ Step 50 points (5 pips) - Reduced sensitivity
    
    # Multiple Trailing Levels
    use_multiple_trailing_levels: bool = True
    trailing_level_1r: float = 0.3  # ATR multiplier at 1R
    trailing_level_2r: float = 0.5  # ATR multiplier at 2R
    trailing_level_3r: float = 0.7  # ATR multiplier at 3R+
    
    # Partial Profit Taking
    use_partial_profit: bool = True
    partial_profit_1r: float = 0.25  # Close 25% at 1R
    partial_profit_2r: float = 0.25  # Close 25% at 2R
    partial_profit_3r: float = 0.50  # Close 50% at 3R
    
    # Momentum-Based Trailing
    use_momentum_trailing: bool = True
    momentum_threshold: float = 1.5  # ATR change for strong momentum
    
    # Time-Based Trailing
    use_time_trailing: bool = True
    early_trailing: float = 0.3  # ATR multiplier < 1 hour
    mid_trailing: float = 0.5   # ATR multiplier 1-4 hours
    late_trailing: float = 0.7  # ATR multiplier > 4 hours
    
    # Trading Mode (Twin/Standard)
    trading_mode: str = "auto"  # "twin", "standard", หรือ "auto" (เลือกอัตโนมัติ)
    auto_twin_quality_threshold: int = 9  # Quality score threshold สำหรับ auto twin mode
    auto_twin_ai_confidence_threshold: float = 0.80  # AI confidence threshold สำหรับ auto twin mode
    twin_trailing_ratio: float = 0.5  # อัตราส่วน lot สำหรับ trailing position (0.5 = 50%)
    standard_aggressive_trailing: bool = True  # ใช้ aggressive trailing สำหรับ standard mode
    
    # Aggressive Trailing Settings (สำหรับ Standard Mode)
    standard_trailing_start_pips: float = 50  # เริ่ม trailing เร็วขึ้น (50 points)
    standard_trailing_step_pips: float = 25  # step น้อยกว่า (25 points)
    standard_trailing_pips: int = 200  # trailing distance น้อยกว่า (200 points)
    
    # Entry Queue
    use_entry_queue: bool = True
    queue_max_size: int = 10  # Maximum signals in queue
    queue_signal_timeout: int = 300  # Signal timeout in seconds (5 minutes)
    use_pullback_entry: bool = True  # Wait for pullback
    use_breakout_entry: bool = True  # Enter on breakout

    # MTF Filter (Set to False for Scalping, True for Trend)
    use_mtf_filter: bool = False # ⚡ Relaxed Mode: Scalping (More Trades)
    
    # Trade Logging
    log_trades: bool = True
    log_file: str = "trade_history.json"
    stats_file: str = "trading_stats.json"
    kpi_file: str = "test_output.txt"
    health_file: str = "health_metrics.txt"

    # Discord Notification
    discord_webhook_url: str = "https://discord.com/api/webhooks/1448337568101040239/GHt7v-jyxpy85gDgqxGQ23Z3q35LevrMj4rnfxGDs09CVJkRrhx9SP2wTmeELJUMQS-K"

    def __post_init__(self):
        # Ensure single-symbol accessors stay in sync with the list
        if not self.symbol:
            self.symbol = self.symbols[0] if self.symbols else ""


config = Config()
# Max achievable quality score (AI 3 + Structure 2 + Zones 3 + Sweep 1 + S/D+S/R 2 + BOS/CHoCH 1 + TV 1 + Confluence 1)
QUALITY_MAX_SCORE = 14


def send_discord_alert(title: str, description: str, color: int = 0x00ff00, fields: Optional[list] = None, thumbnail: Optional[str] = None):
    """ส่งแจ้งเตือนเข้า Discord (Beautiful Embed)"""
    if not config.discord_webhook_url:
        return
    
    fields = fields or []

    data = {
        "embeds": [{
            "author": {"name": "GOLD SMC AI BOT"},
            "title": title,
            "description": description,
            "color": color,
            "fields": fields,
            "thumbnail": {"url": thumbnail} if thumbnail else None,
            "footer": {"text": "🤖 GOLD SMC AI BOT v9.0 | ULTIMATE ARSENAL"},
            "timestamp": datetime.utcnow().isoformat()
        }]
    }
    
    try:
        # Add timeout to prevent hanging
        requests.post(config.discord_webhook_url, json=data, timeout=5)
    except Exception as e:
        pass  # Silent fail - don't block bot


def get_htf_analysis(symbol: str) -> Dict:
    """วิเคราะห์ Timeframe ใหญ่ (H1) เพื่อกรอง Trend"""
    
    # Fetch H1 Data
    df_h1 = get_candles(symbol, mt5.TIMEFRAME_H1, 200)
    if df_h1 is None or len(df_h1) < 100:
        return {'trend': 'NEUTRAL', 'rsi': 50}
    
    # Calculate HTF Indicators
    top_result = {'trend': 'NEUTRAL', 'rsi': 50}
    
    try:
        df_h1['ema_50'] = ta.trend.ema_indicator(df_h1['close'], window=50)
        df_h1['ema_200'] = ta.trend.ema_indicator(df_h1['close'], window=200)
        df_h1['rsi'] = ta.momentum.rsi(df_h1['close'], window=14)
        
        current_close = df_h1['close'].iloc[-1]
        ema_50 = df_h1['ema_50'].iloc[-1]
        ema_200 = df_h1['ema_200'].iloc[-1]
        rsi = df_h1['rsi'].iloc[-1]
        
        # Determine Trend
        if current_close > ema_50 and ema_50 > ema_200:
            trend = "UP_STRONG"
        elif current_close > ema_50:
            trend = "UP"
        elif current_close < ema_50 and ema_50 < ema_200:
            trend = "DOWN_STRONG"
        elif current_close < ema_50:
            trend = "DOWN"
        else:
            trend = "NEUTRAL"
            
        top_result = {
            'trend': trend,
            'rsi': rsi,
            'ema_50': ema_50,
            'ema_200': ema_200
        }
    except:
        pass
        
    return top_result


def calculate_adaptive_ai_threshold(df: pd.DataFrame, base_threshold: float = 0.65,
                                   recent_accuracy: float = None) -> float:
    """
    Calculate adaptive AI confidence threshold based on market conditions
    
    Args:
        df: DataFrame with market data
        base_threshold: Base threshold (default 0.65)
        recent_accuracy: Recent AI accuracy (0-1), if available
        
    Returns:
        Adaptive threshold value
    """
    try:
        # Detect market regime
        market_regime = "RANGING"
        if 'atr' in df.columns and len(df) >= 20:
            # Use ADX or volatility to determine regime
            if 'adx' in df.columns:
                adx_value = df['adx'].iloc[-1]
                if adx_value > 25:
                    market_regime = "TRENDING"
            else:
                # Use ATR z-score as proxy
                atr_mean = df['atr'].rolling(20).mean().iloc[-1]
                atr_std = df['atr'].rolling(20).std().iloc[-1]
                current_atr = df['atr'].iloc[-1]
                if atr_std > 0:
                    atr_z = (current_atr - atr_mean) / atr_std
                    if atr_z > 1.0:  # High volatility often means trending
                        market_regime = "TRENDING"
        
        # Adjust threshold based on regime
        if market_regime == "TRENDING":
            # Trending markets: lower threshold (easier entries)
            threshold = base_threshold * 0.95  # 5% lower
        else:
            # Ranging markets: higher threshold (stricter entries)
            threshold = base_threshold * 1.05  # 5% higher
        
        # Adjust based on recent AI accuracy
        if recent_accuracy is not None:
            if recent_accuracy > 0.70:
                # High accuracy: can lower threshold slightly
                threshold *= 0.98
            elif recent_accuracy < 0.50:
                # Low accuracy: raise threshold
                threshold *= 1.10
        
        # Clamp to reasonable range
        threshold = max(0.50, min(0.85, threshold))
        
        return threshold
    
    except Exception as e:
        logger.error(f"Error calculating adaptive threshold: {e}", exc_info=True)
        return base_threshold


# ==============================================================================
# TRADE STATISTICS & LOGGING
# ==============================================================================

class TradeLogger:
    """บันทึกและติดตามผลเทรด"""
    
    def __init__(self, log_file: str, stats_file: str):
        self.log_file = Path(log_file)
        self.stats_file = Path(stats_file)
        self.kpi_file = Path(config.kpi_file)
        self.health_file = Path(config.health_file)
        self.trades: List[Dict] = []
        self.daily_stats: Dict = {}
        self.starting_balance: float = 0
        self.ai_predictions: List[Dict] = []
        self.consecutive_losses: int = 0
        self.last_loss_time: Optional[datetime] = None
        self.backtests: List[Dict] = []
        self.load()
    
    def load(self):
        """โหลดข้อมูลจากไฟล์"""
        if self.log_file.exists():
            try:
                with open(self.log_file, 'r') as f:
                    self.trades = json.load(f)
            except:
                self.trades = []
        
        if self.stats_file.exists():
            try:
                with open(self.stats_file, 'r') as f:
                    data = json.load(f)
                    self.daily_stats = data.get('daily_stats', {})
                    self.starting_balance = data.get('starting_balance', 0)
                    self.ai_predictions = data.get('ai_predictions', [])
                    self.consecutive_losses = data.get('consecutive_losses', 0)
                    last_loss = data.get('last_loss_time')
                    if last_loss:
                        self.last_loss_time = datetime.fromisoformat(last_loss)
                    self.backtests = data.get('backtests', [])
            except:
                pass
    
    def save(self):
        """บันทึกลงไฟล์"""
        with open(self.log_file, 'w') as f:
            json.dump(self.trades, f, indent=2, default=str)
        
        with open(self.stats_file, 'w') as f:
            json.dump({
                'daily_stats': self.daily_stats,
                'starting_balance': self.starting_balance,
                'ai_predictions': self.ai_predictions[-100:],  # เก็บแค่ 100 รายการล่าสุด
                'consecutive_losses': self.consecutive_losses,
                'last_loss_time': self.last_loss_time.isoformat() if self.last_loss_time else None,
                'backtests': self.backtests[-5:]
            }, f, indent=2, default=str)
        
        # Update human-readable KPI snapshot for quick inspection/backtests
        self._write_kpis()
    
    def log_trade(self, trade_data: Dict):
        """บันทึกการเทรด"""
        trade_data['timestamp'] = datetime.now().isoformat()
        self.trades.append(trade_data)
        
        # อัพเดท Daily Stats
        today = datetime.now().strftime('%Y-%m-%d')
        if today not in self.daily_stats:
            self.daily_stats[today] = {
                'trades': 0,
                'wins': 0,
                'losses': 0,
                'profit': 0.0,
                'ai_correct': 0,
                'ai_total': 0
            }
        
        self.daily_stats[today]['trades'] += 1
        self.save()
    
    def log_trade_close(self, ticket: int, profit: float, ai_was_correct: bool = None):
        """บันทึกเมื่อปิดเทรด"""
        # #region agent log
        import json
        try:
            with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a', encoding='utf-8') as f:
                f.write(json.dumps({"id":f"log_close_{ticket}","timestamp":int(__import__('time').time()*1000),"location":"gold_smc_ai_bot.py:680","message":"log_trade_close called","data":{"ticket":ticket,"profit":profit},"sessionId":"debug-session","runId":"run1","hypothesisId":"C"})+'\n')
        except: pass
        # #endregion
        today = datetime.now().strftime('%Y-%m-%d')
        
        # Initialize daily_stats for today if it doesn't exist
        if today not in self.daily_stats:
            self.daily_stats[today] = {'trades': 0, 'wins': 0, 'losses': 0, 'profit': 0.0, 'ai_correct': 0, 'ai_total': 0}
        
        old_profit = self.daily_stats[today]['profit']
        old_wins = self.daily_stats[today]['wins']
        old_losses = self.daily_stats[today]['losses']
        self.daily_stats[today]['profit'] += profit
        
        if profit > 0:
            self.daily_stats[today]['wins'] += 1
        else:
            self.daily_stats[today]['losses'] += 1
        # #region agent log
        try:
            with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a', encoding='utf-8') as f:
                f.write(json.dumps({"id":f"log_close2_{ticket}","timestamp":int(__import__('time').time()*1000),"location":"gold_smc_ai_bot.py:693","message":"log_trade_close updated stats","data":{"today":today,"ticket":ticket,"profit":profit,"old_profit":old_profit,"new_profit":self.daily_stats[today]['profit'],"old_wins":old_wins,"new_wins":self.daily_stats[today]['wins'],"old_losses":old_losses,"new_losses":self.daily_stats[today]['losses']},"sessionId":"debug-session","runId":"run1","hypothesisId":"C"})+'\n')
        except: pass
        # #endregion
        
        if ai_was_correct is not None:
            self.daily_stats[today]['ai_total'] += 1
            if ai_was_correct:
                self.daily_stats[today]['ai_correct'] += 1
        
        if profit < 0:
            self.consecutive_losses += 1
            self.last_loss_time = datetime.now()
        else:
            self.consecutive_losses = 0
        
        self.save()
    
    def log_ai_prediction(self, direction: str, confidence: float, actual_move: float):
        """บันทึก AI Prediction สำหรับคำนวณความแม่นยำ"""
        self.ai_predictions.append({
            'timestamp': datetime.now().isoformat(),
            'direction': direction,
            'confidence': confidence,
            'actual_move': actual_move,
            'correct': (direction == "UP" and actual_move > 0) or (direction == "DOWN" and actual_move < 0)
        })
        
        # เก็บแค่ 100 รายการล่าสุด
        if len(self.ai_predictions) > 100:
            self.ai_predictions = self.ai_predictions[-100:]
        
        self.save()
    
    def get_daily_pnl(self) -> float:
        """ดึง P/L วันนี้"""
        today = datetime.now().strftime('%Y-%m-%d')
        if today in self.daily_stats:
            return self.daily_stats[today]['profit']
        return 0.0
    
    def get_daily_trades(self) -> int:
        """ดึงจำนวนเทรดวันนี้"""
        today = datetime.now().strftime('%Y-%m-%d')
        if today in self.daily_stats:
            return self.daily_stats[today]['trades']
        return 0
    
    def get_today_win_rate(self) -> Tuple[float, int, int]:
        """คำนวณ Win Rate วันนี้"""
        today = datetime.now().strftime('%Y-%m-%d')
        if today in self.daily_stats:
            today_stats = self.daily_stats[today]
            wins = today_stats.get('wins', 0)
            losses = today_stats.get('losses', 0)
            total = wins + losses
            
            if total == 0:
                return 0.0, 0, 0
            
            return (wins / total) * 100, wins, losses
        return 0.0, 0, 0
    
    def get_win_rate(self) -> Tuple[float, int, int]:
        """คำนวณ Win Rate"""
        total_wins = sum(d.get('wins', 0) for d in self.daily_stats.values())
        total_losses = sum(d.get('losses', 0) for d in self.daily_stats.values())
        total = total_wins + total_losses
        
        if total == 0:
            return 0.0, 0, 0
        
        return (total_wins / total) * 100, total_wins, total_losses
    
    def get_ai_accuracy(self) -> float:
        """คำนวณความแม่นยำของ AI"""
        if not self.ai_predictions:
            return 0.0
        
        correct = sum(1 for p in self.ai_predictions if p.get('correct', False))
        return (correct / len(self.ai_predictions)) * 100
    
    def set_starting_balance(self, balance: float):
        """ตั้งค่า Starting Balance"""
        if self.starting_balance == 0:
            self.starting_balance = balance
            self.save()
            
    def sync_balance(self, current_balance: float):
        """ซิงค์กำไรกับ Balance จริง"""
        # #region agent log
        import json
        try:
            with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a', encoding='utf-8') as f:
                f.write(json.dumps({"id":f"log_sync_{id(self)}","timestamp":int(__import__('time').time()*1000),"location":"gold_smc_ai_bot.py:778","message":"sync_balance called","data":{"current_balance":current_balance,"starting_balance":self.starting_balance},"sessionId":"debug-session","runId":"run1","hypothesisId":"B"})+'\n')
        except: pass
        # #endregion
        if self.starting_balance > 0:
            real_profit = current_balance - self.starting_balance
            
            today = datetime.now().strftime('%Y-%m-%d')
            if today not in self.daily_stats:
                self.daily_stats[today] = {'trades': 0, 'wins': 0, 'losses': 0, 'profit': 0.0, 'ai_correct': 0, 'ai_total': 0}
            
            # บังคับอัพเดทค่า Profit ให้ตรงกับ Balance จริง
            # หมายเหตุ: วิธีนี้จะทำให้ค่า Profit แม่นยำที่สุด แต่จะไม่รู้ว่ามาจากกี่ Trade ถ้าเราไม่ได้บันทึก Trade ครบ
            old_profit = self.daily_stats[today]['profit']
            old_wins = self.daily_stats[today]['wins']
            old_losses = self.daily_stats[today]['losses']
            profit_updated = False
            
            if abs(self.daily_stats[today]['profit'] - real_profit) > 0.01:
                profit_delta = real_profit - old_profit
                self.daily_stats[today]['profit'] = real_profit
                profit_updated = True
            
            # FIX: If wins/losses are 0 but there's profit and trades, infer wins/losses
            # This handles the case where log_trade_close() wasn't called but sync_balance() updated profit
            # Also handles existing inconsistent data where profit is set but wins/losses are 0
            if old_wins == 0 and old_losses == 0 and self.daily_stats[today]['trades'] > 0:
                current_profit = self.daily_stats[today]['profit']
                if profit_updated:
                    # If profit increased, infer at least one win
                    if profit_delta > 0.01:
                        self.daily_stats[today]['wins'] = 1
                    # If profit decreased, infer at least one loss
                    elif profit_delta < -0.01:
                        self.daily_stats[today]['losses'] = 1
                # If profit is positive overall, infer at least one win
                if current_profit > 0.01 and self.daily_stats[today]['wins'] == 0 and self.daily_stats[today]['losses'] == 0:
                    self.daily_stats[today]['wins'] = 1
                # If profit is negative overall, infer at least one loss
                elif current_profit < -0.01 and self.daily_stats[today]['wins'] == 0 and self.daily_stats[today]['losses'] == 0:
                    self.daily_stats[today]['losses'] = 1
            
            if profit_updated or (old_wins == 0 and old_losses == 0 and self.daily_stats[today]['trades'] > 0 and (self.daily_stats[today]['wins'] > 0 or self.daily_stats[today]['losses'] > 0)):
                # #region agent log
                try:
                    with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a', encoding='utf-8') as f:
                        f.write(json.dumps({"id":f"log_sync2_{id(self)}","timestamp":int(__import__('time').time()*1000),"location":"gold_smc_ai_bot.py:815","message":"sync_balance updating profit/wins/losses","data":{"today":today,"old_profit":old_profit,"new_profit":self.daily_stats[today]['profit'],"profit_updated":profit_updated,"old_wins":old_wins,"old_losses":old_losses,"new_wins":self.daily_stats[today]['wins'],"new_losses":self.daily_stats[today]['losses'],"trades":self.daily_stats[today]['trades']},"sessionId":"debug-session","runId":"post-fix","hypothesisId":"B"})+'\n')
                except: pass
                # #endregion
                self.save()

    def get_consecutive_losses(self) -> int:
        return self.consecutive_losses

    def get_last_loss_time(self) -> Optional[datetime]:
        return self.last_loss_time

    def clear_loss_streak(self):
        self.consecutive_losses = 0
        self.last_loss_time = None
        self.save()

    def _compute_kpis(self) -> Dict:
        wins = sum(d.get('wins', 0) for d in self.daily_stats.values())
        losses = sum(d.get('losses', 0) for d in self.daily_stats.values())
        trades = sum(d.get('trades', 0) for d in self.daily_stats.values())
        profit = sum(d.get('profit', 0.0) for d in self.daily_stats.values())
        win_rate = (wins / max(1, wins + losses)) * 100
        ai_acc = self.get_ai_accuracy()
        return {
            "trades": trades,
            "wins": wins,
            "losses": losses,
            "win_rate": round(win_rate, 2),
            "pnl": round(profit, 2),
            "ai_accuracy": round(ai_acc, 2),
            "consecutive_losses": self.consecutive_losses
        }

    def _write_kpis(self):
        """Persist KPIs to text for quick regression/backtest diffs"""
        try:
            kpis = self._compute_kpis()
            lines = [
                f"Trades: {kpis['trades']}",
                f"Wins: {kpis['wins']} | Losses: {kpis['losses']} | WinRate: {kpis['win_rate']}%",
                f"PnL: {kpis['pnl']}",
                f"AI Accuracy: {kpis['ai_accuracy']}%",
                f"Consecutive Losses: {kpis['consecutive_losses']}"
            ]
            self.kpi_file.write_text("\n".join(lines))
        except Exception as e:
            logger.debug(f"KPI write failed: {e}")
    
    def write_health_snapshot(self, spread: float = None, balance: float = None):
        """Quick health metrics for monitoring (non-blocking)"""
        try:
            wins = sum(d.get('wins', 0) for d in self.daily_stats.values())
            losses = sum(d.get('losses', 0) for d in self.daily_stats.values())
            trades = sum(d.get('trades', 0) for d in self.daily_stats.values())
            profit = sum(d.get('profit', 0.0) for d in self.daily_stats.values())
            win_rate = (wins / max(1, wins + losses)) * 100
            lines = [
                f"Health snapshot @ {datetime.utcnow().isoformat()}Z",
                f"Trades: {trades} | WinRate: {win_rate:.2f}% | PnL: {profit:.2f}",
                f"ConsecutiveLosses: {self.consecutive_losses}",
                f"Spread: {spread if spread is not None else 'N/A'}",
                f"Balance: {balance if balance is not None else 'N/A'}",
            ]
            self.health_file.write_text("\n".join(lines))
        except Exception as e:
            logger.debug(f"Health snapshot failed: {e}")

    def record_backtest_result(self, name: str, metrics: Dict):
        """Store offline backtest results for comparison"""
        snapshot = {
            "name": name,
            "timestamp": datetime.now().isoformat(),
            "metrics": metrics
        }
        self.backtests.append(snapshot)
        self.save()


# Global Trade Logger
trade_logger: TradeLogger = None


class EntryTypeTracker:
    """
    📊 ติดตามประสิทธิภาพตาม Entry Type
    เก็บสถิติ: win rate, total trades, total profit per entry type
    """
    
    def __init__(self, stats_file: str = "entry_type_stats.json"):
        self.stats_file = Path(stats_file)
        self.stats: Dict[str, Dict] = {}  # {entry_type: {wins, losses, total_profit, trades}}
        self.load()
    
    def load(self):
        """โหลดข้อมูลจากไฟล์"""
        if self.stats_file.exists():
            try:
                with open(self.stats_file, 'r') as f:
                    self.stats = json.load(f)
            except Exception as e:
                logger.debug(f"EntryTypeTracker load error: {e}")
                self.stats = {}
    
    def save(self):
        """บันทึกลงไฟล์"""
        try:
            with open(self.stats_file, 'w') as f:
                json.dump(self.stats, f, indent=2, default=str)
        except Exception as e:
            logger.debug(f"EntryTypeTracker save error: {e}")
    
    def update(self, entry_type: str, profit: float):
        """
        อัพเดทสถิติเมื่อ trade ปิด
        Args:
            entry_type: ประเภทการเข้า (e.g., "ORDER_BLOCK", "STRUCTURE_BREAK")
            profit: กำไร/ขาดทุนของ trade
        """
        if not entry_type:
            entry_type = "STANDARD"
        
        # Normalize entry_type: convert to uppercase and validate
        entry_type = entry_type.upper()
        
        # Check if entry_type is valid, if not use STANDARD
        # Note: is_valid_entry_type is defined later, so we check manually here
        valid_types = {
            # ⚡ REMOVED: "AI_HIGH_CONFIDENCE" - ลบออกเพราะทำให้ขาดทุนทุกครั้ง
            "STRUCTURE_BREAK", "ORDER_BLOCK", "FVG",
            "TREND_FOLLOWING", "CONFLUENCE", "OTE", "LIQUIDITY_SWEEP",
            "MOMENTUM", "SIDEWAY", "STANDARD"
        }
        if entry_type not in valid_types:
            entry_type = "STANDARD"
        
        if entry_type not in self.stats:
            self.stats[entry_type] = {
                'wins': 0,
                'losses': 0,
                'total_profit': 0.0,
                'trades': 0,
                'win_rate': 0.0,
                'avg_profit': 0.0
            }
        
        self.stats[entry_type]['trades'] += 1
        self.stats[entry_type]['total_profit'] += profit
        
        if profit > 0:
            self.stats[entry_type]['wins'] += 1
        else:
            self.stats[entry_type]['losses'] += 1
        
        # Calculate win rate
        total = self.stats[entry_type]['wins'] + self.stats[entry_type]['losses']
        if total > 0:
            self.stats[entry_type]['win_rate'] = (self.stats[entry_type]['wins'] / total) * 100
        
        # Calculate average profit
        if self.stats[entry_type]['trades'] > 0:
            self.stats[entry_type]['avg_profit'] = self.stats[entry_type]['total_profit'] / self.stats[entry_type]['trades']
        
        self.save()
    
    def get_statistics(self, entry_type: str = None) -> Dict:
        """
        ดึงสถิติของ entry type
        Args:
            entry_type: ถ้าไม่ระบุจะคืนค่าทั้งหมด
        Returns:
            Dictionary with statistics
        """
        if entry_type:
            return self.stats.get(entry_type, {
                'wins': 0, 'losses': 0, 'total_profit': 0.0, 
                'trades': 0, 'win_rate': 0.0, 'avg_profit': 0.0
            })
        return self.stats.copy()
    
    def get_best_entry_types(self, limit: int = 5) -> List[Tuple[str, Dict]]:
        """
        ดึง entry types ที่ดีที่สุด (เรียงตาม win rate และ total profit)
        Args:
            limit: จำนวน entry types ที่ต้องการ
        Returns:
            List of (entry_type, stats) tuples sorted by performance
        """
        # Filter entry types with at least 3 trades for reliability
        filtered = {
            et: stats for et, stats in self.stats.items() 
            if stats.get('trades', 0) >= 3
        }
        
        # Sort by win rate first, then by total profit
        sorted_types = sorted(
            filtered.items(),
            key=lambda x: (x[1].get('win_rate', 0), x[1].get('total_profit', 0)),
            reverse=True
        )
        
        return sorted_types[:limit]
    
    def get_summary(self) -> Dict:
        """ดึงสรุปสถิติทั้งหมด"""
        total_trades = sum(s.get('trades', 0) for s in self.stats.values())
        total_wins = sum(s.get('wins', 0) for s in self.stats.values())
        total_losses = sum(s.get('losses', 0) for s in self.stats.values())
        total_profit = sum(s.get('total_profit', 0.0) for s in self.stats.values())
        
        overall_win_rate = (total_wins / (total_wins + total_losses) * 100) if (total_wins + total_losses) > 0 else 0.0
        
        return {
            'total_trades': total_trades,
            'total_wins': total_wins,
            'total_losses': total_losses,
            'total_profit': total_profit,
            'overall_win_rate': overall_win_rate,
            'entry_types_count': len(self.stats),
            'best_types': self.get_best_entry_types(3)
        }


# Global Entry Type Tracker
entry_type_tracker: EntryTypeTracker = None

# Global mapping: ticket -> entry_type (for tracking closed trades)
ticket_entry_type_map: Dict[int, str] = {}

# Global mapping: ticket -> signal data (for learning from trade results)
ticket_signal_map: Dict[int, Dict] = {}


class TradeResultLearner:
    """
    🧠 Full Learning System - เรียนรู้จากผลการเทรดจริง
    - เก็บ trade results พร้อม features และ predictions
    - สร้าง training data จาก trades ที่ปิดแล้ว
    - Fine-tune models ด้วยผลลัพธ์จริง
    - Online learning แบบ incremental
    """
    
    def __init__(self, max_buffer_size: int = 50):
        self.trade_results: List[Dict] = []  # Store completed trades
        self.learning_buffer: List[Dict] = []  # Buffer for batch learning
        self.max_buffer_size = max_buffer_size
        self.min_trades_for_learning = 10  # Minimum trades before learning
        self.learning_count = 0
        
    def record_trade_result(self, ticket: int, signal: Dict, actual_profit: float, 
                          actual_direction: str, entry_features: np.ndarray = None):
        """
        บันทึกผลการเทรดพร้อมข้อมูลสำหรับการเรียนรู้
        
        Args:
            ticket: Trade ticket number
            signal: Original signal dictionary
            actual_profit: Actual profit/loss
            actual_direction: Actual price direction (UP/DOWN/NEUTRAL)
            entry_features: Features at entry time (optional)
        """
        trade_record = {
            'ticket': ticket,
            'timestamp': datetime.now().isoformat(),
            'signal': signal.copy(),
            'actual_profit': actual_profit,
            'actual_direction': actual_direction,
            'predicted_direction': signal.get('ai_direction', 'NEUTRAL'),
            'predicted_confidence': signal.get('ai_confidence', 0.0),
            'entry_type': signal.get('entry_type', 'STANDARD'),
            'entry_features': entry_features,
            'was_correct': self._check_prediction_correct(signal.get('ai_direction', 'NEUTRAL'), actual_direction),
            'profit_ratio': actual_profit / abs(signal.get('sl', 1) - signal.get('price', 1)) if signal.get('sl') else 0
        }
        
        self.trade_results.append(trade_record)
        self.learning_buffer.append(trade_record)
        
        # Keep only recent trades
        if len(self.trade_results) > 200:
            self.trade_results = self.trade_results[-200:]
        
        # Keep buffer size manageable
        if len(self.learning_buffer) > self.max_buffer_size:
            self.learning_buffer = self.learning_buffer[-self.max_buffer_size:]
    
    def _check_prediction_correct(self, predicted: str, actual: str) -> bool:
        """ตรวจสอบว่าการทำนายถูกต้องหรือไม่"""
        if predicted == "UP" and actual in ["UP", "NEUTRAL"]:
            return True
        if predicted == "DOWN" and actual in ["DOWN", "NEUTRAL"]:
            return True
        if predicted == "NEUTRAL" and actual == "NEUTRAL":
            return True
        return False
    
    def create_training_data(self, feature_engine) -> Tuple[np.ndarray, np.ndarray]:
        """
        สร้าง training data จาก trade results
        
        Returns:
            X: Features array
            y: Labels array (one-hot encoded: [UP, DOWN, NEUTRAL])
        """
        if len(self.learning_buffer) < self.min_trades_for_learning:
            return None, None
        
        X_list = []
        y_list = []
        
        for trade in self.learning_buffer:
            # Use stored features if available
            if trade.get('entry_features') is not None:
                features = trade['entry_features']
            else:
                # Try to reconstruct from signal (limited)
                # This is a fallback - ideally features should be stored
                continue
            
            # Create label from actual direction
            actual_dir = trade['actual_direction']
            if actual_dir == "UP":
                y_list.append([1, 0, 0])
            elif actual_dir == "DOWN":
                y_list.append([0, 1, 0])
            else:
                y_list.append([0, 0, 1])
            
            X_list.append(features)
        
        if len(X_list) == 0:
            return None, None
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        return X, y
    
    def update_models(self, ai_predictor, feature_engine=None):
        """
        อัพเดท models ด้วยผลการเทรดจริง (Online Learning)
        
        Args:
            ai_predictor: AI predictor instance to update
            feature_engine: Feature engine for creating features (optional)
        """
        if len(self.learning_buffer) < self.min_trades_for_learning:
            return False
        
        try:
            # Try to use stored features first
            X_list = []
            y_list = []
            for trade in self.learning_buffer:
                if trade.get('entry_features') is not None:
                    features = trade['entry_features']
                    actual_dir = trade['actual_direction']
                    if actual_dir == "UP":
                        y_list.append([1, 0, 0])
                    elif actual_dir == "DOWN":
                        y_list.append([0, 1, 0])
                    else:
                        y_list.append([0, 0, 1])
                    X_list.append(features)
            
            if len(X_list) == 0:
                # No features stored - skip this update
                return False
            
            X = np.array(X_list)
            y = np.array(y_list)
            
            # Quick fine-tuning (1-2 epochs only)
            if hasattr(ai_predictor, 'fine_tune_with_data'):
                success = ai_predictor.fine_tune_with_data(X, y, epochs=2)
                if success:
                    self.learning_count += 1
                    # Clear buffer after learning (keep some for next batch)
                    if len(self.learning_buffer) > self.min_trades_for_learning:
                        self.learning_buffer = self.learning_buffer[-self.min_trades_for_learning:]
                    return True
            
            return False
            
        except Exception as e:
            logger.debug(f"TradeResultLearner update error: {e}")
            return False
    
    def get_learning_stats(self) -> Dict:
        """ดึงสถิติการเรียนรู้"""
        if not self.trade_results:
            return {}
        
        total_trades = len(self.trade_results)
        correct_predictions = sum(1 for t in self.trade_results if t.get('was_correct', False))
        accuracy = (correct_predictions / total_trades * 100) if total_trades > 0 else 0
        
        return {
            'total_trades_learned': total_trades,
            'learning_updates': self.learning_count,
            'prediction_accuracy': accuracy,
            'buffer_size': len(self.learning_buffer),
            'ready_for_learning': len(self.learning_buffer) >= self.min_trades_for_learning
        }


# Global Trade Result Learner
trade_result_learner: TradeResultLearner = None


class ContinuousAccuracyTracker:
    """
    📊 Continuous Accuracy Tracking - ติดตามความแม่นยำแยกตามเงื่อนไขต่างๆ
    - Market Regime (trending/ranging/volatile)
    - Entry Type
    - Time of Day
    - Day of Week
    """
    
    def __init__(self):
        self.regime_accuracy = {}  # {regime: {correct, total, accuracy}}
        self.entry_type_accuracy = {}  # {entry_type: {correct, total, accuracy}}
        self.hour_accuracy = {}  # {hour: {correct, total, accuracy}}
        self.day_accuracy = {}  # {day_of_week: {correct, total, accuracy}}
        self.combined_accuracy = {}  # {f"{regime}_{entry_type}": {correct, total, accuracy}}
    
    def record_prediction(self, predicted: str, actual: str, regime: str = None, 
                         entry_type: str = None, timestamp: datetime = None):
        """
        บันทึกการทำนายและผลลัพธ์จริง
        
        Args:
            predicted: Predicted direction
            actual: Actual direction
            regime: Market regime
            entry_type: Entry type
            timestamp: Timestamp of prediction
        """
        was_correct = (
            (predicted == "UP" and actual in ["UP", "NEUTRAL"]) or
            (predicted == "DOWN" and actual in ["DOWN", "NEUTRAL"]) or
            (predicted == "NEUTRAL" and actual == "NEUTRAL")
        )
        
        if timestamp is None:
            timestamp = datetime.now()
        
        # Track by regime
        if regime:
            if regime not in self.regime_accuracy:
                self.regime_accuracy[regime] = {'correct': 0, 'total': 0, 'accuracy': 0.0}
            self.regime_accuracy[regime]['total'] += 1
            if was_correct:
                self.regime_accuracy[regime]['correct'] += 1
            self.regime_accuracy[regime]['accuracy'] = (
                self.regime_accuracy[regime]['correct'] / self.regime_accuracy[regime]['total'] * 100
            )
        
        # Track by entry type
        if entry_type:
            if entry_type not in self.entry_type_accuracy:
                self.entry_type_accuracy[entry_type] = {'correct': 0, 'total': 0, 'accuracy': 0.0}
            self.entry_type_accuracy[entry_type]['total'] += 1
            if was_correct:
                self.entry_type_accuracy[entry_type]['correct'] += 1
            self.entry_type_accuracy[entry_type]['accuracy'] = (
                self.entry_type_accuracy[entry_type]['correct'] / self.entry_type_accuracy[entry_type]['total'] * 100
            )
        
        # Track by hour
        hour = timestamp.hour
        if hour not in self.hour_accuracy:
            self.hour_accuracy[hour] = {'correct': 0, 'total': 0, 'accuracy': 0.0}
        self.hour_accuracy[hour]['total'] += 1
        if was_correct:
            self.hour_accuracy[hour]['correct'] += 1
        self.hour_accuracy[hour]['accuracy'] = (
            self.hour_accuracy[hour]['correct'] / self.hour_accuracy[hour]['total'] * 100
        )
        
        # Track by day of week
        day = timestamp.weekday()
        if day not in self.day_accuracy:
            self.day_accuracy[day] = {'correct': 0, 'total': 0, 'accuracy': 0.0}
        self.day_accuracy[day]['total'] += 1
        if was_correct:
            self.day_accuracy[day]['correct'] += 1
        self.day_accuracy[day]['accuracy'] = (
            self.day_accuracy[day]['correct'] / self.day_accuracy[day]['total'] * 100
        )
        
        # Track combined (regime + entry_type)
        if regime and entry_type:
            key = f"{regime}_{entry_type}"
            if key not in self.combined_accuracy:
                self.combined_accuracy[key] = {'correct': 0, 'total': 0, 'accuracy': 0.0}
            self.combined_accuracy[key]['total'] += 1
            if was_correct:
                self.combined_accuracy[key]['correct'] += 1
            self.combined_accuracy[key]['accuracy'] = (
                self.combined_accuracy[key]['correct'] / self.combined_accuracy[key]['total'] * 100
            )
    
    def get_best_conditions(self, limit: int = 5) -> List[Tuple[str, Dict]]:
        """
        ดึงเงื่อนไขที่ดีที่สุด (accuracy สูงสุด)
        
        Returns:
            List of (condition, stats) tuples
        """
        all_conditions = []
        
        # Add regime conditions
        for regime, stats in self.regime_accuracy.items():
            if stats['total'] >= 5:  # Minimum 5 samples
                all_conditions.append((f"Regime:{regime}", stats))
        
        # Add entry type conditions
        for et, stats in self.entry_type_accuracy.items():
            if stats['total'] >= 5:
                all_conditions.append((f"EntryType:{et}", stats))
        
        # Add combined conditions
        for key, stats in self.combined_accuracy.items():
            if stats['total'] >= 3:
                all_conditions.append((f"Combined:{key}", stats))
        
        # Sort by accuracy
        sorted_conditions = sorted(all_conditions, key=lambda x: x[1]['accuracy'], reverse=True)
        return sorted_conditions[:limit]
    
    def get_accuracy_by_regime(self, regime: str) -> float:
        """ดึง accuracy ตาม regime"""
        return self.regime_accuracy.get(regime, {}).get('accuracy', 0.0)
    
    def get_accuracy_by_entry_type(self, entry_type: str) -> float:
        """ดึง accuracy ตาม entry type"""
        return self.entry_type_accuracy.get(entry_type, {}).get('accuracy', 0.0)
    
    def get_best_hours(self, limit: int = 3) -> List[Tuple[int, Dict]]:
        """ดึงชั่วโมงที่ดีที่สุด"""
        hours = [(h, stats) for h, stats in self.hour_accuracy.items() if stats['total'] >= 5]
        return sorted(hours, key=lambda x: x[1]['accuracy'], reverse=True)[:limit]


# Global Continuous Accuracy Tracker
continuous_accuracy_tracker: ContinuousAccuracyTracker = None

# ==============================================================================
# DEEP LEARNING - ENSEMBLE AI SYSTEM (LSTM + GRU + RF)
# ==============================================================================

class EnsembleAIPredictor:
    """
    🧠 Triple AI Ensemble System:
    1. LSTM - Long Short-Term Memory (จับ patterns ระยะยาว)
    2. GRU - Gated Recurrent Unit (เร็วกว่า LSTM)
    3. Random Forest - Machine Learning (ไม่ต้อง sequence)
    
    ใช้ Voting System: ถ้า 2 ใน 3 ทำนายตรงกัน = Signal แม่นยำ
    """
    
    def __init__(self, lookback: int = 60):
        self.lookback = lookback
        self.lstm_model = None
        self.gru_model = None
        self.rf_model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.is_trained = False
        self.last_train_time = None
        self.train_interval = 300  # ⚡ RTX 5060 Power: Retrain ทุก 5 นาที
        self.prediction_history: List[Dict] = []
        self.accuracy_score: float = 0.0
        self.model_scores = {'lstm': 0.0, 'gru': 0.0, 'rf': 0.0}
        self.feature_names = []
        
    def build_lstm_model(self, input_shape: Tuple[int, int]) -> Sequential:
        """สร้าง LSTM Model"""
        model = Sequential([
            Input(shape=input_shape),
            LSTM(256, return_sequences=True), # Layer 1 (Huge)
            BatchNormalization(),
            Dropout(0.3),
            LSTM(128, return_sequences=True), # Layer 2
            BatchNormalization(),
            Dropout(0.3),
            LSTM(64, return_sequences=True),  # Layer 3
            BatchNormalization(),
            Dropout(0.3),
            LSTM(32, return_sequences=False), # Layer 4
            Dropout(0.2),
            Dense(64, activation='relu'),
            Dense(32, activation='relu'),
            Dense(3, activation='softmax')
        ])
        model.compile(optimizer=Adam(learning_rate=0.0005), loss='categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def build_gru_model(self, input_shape: Tuple[int, int]) -> Sequential:
        """สร้าง GRU Model (เร็วกว่า LSTM)"""
        model = Sequential([
            Input(shape=input_shape),
            GRU(256, return_sequences=True), # Layer 1
            BatchNormalization(),
            Dropout(0.3),
            GRU(128, return_sequences=True), # Layer 2
            BatchNormalization(),
            Dropout(0.3),
            GRU(64, return_sequences=True),  # Layer 3
            BatchNormalization(),
            Dropout(0.3),
            GRU(32, return_sequences=False), # Layer 4
            Dropout(0.2),
            Dense(64, activation='relu'),
            Dense(3, activation='softmax')
        ])
        model.compile(optimizer=Adam(learning_rate=0.0008), loss='categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """เตรียม Features ทั้งหมด (30+ indicators)"""
        features = df[['open', 'high', 'low', 'close', 'tick_volume']].copy()
        
        # === MOMENTUM INDICATORS ===
        features['rsi'] = ta.momentum.rsi(df['close'], window=14)
        features['rsi_6'] = ta.momentum.rsi(df['close'], window=6)
        features['stoch_k'] = ta.momentum.stoch(df['high'], df['low'], df['close'], window=14, smooth_window=3)
        features['stoch_d'] = ta.momentum.stoch_signal(df['high'], df['low'], df['close'], window=14, smooth_window=3)
        features['williams_r'] = ta.momentum.williams_r(df['high'], df['low'], df['close'], lbp=14)
        features['roc'] = ta.momentum.roc(df['close'], window=12)
        features['tsi'] = ta.momentum.tsi(df['close'], window_slow=25, window_fast=13)
        features['uo'] = ta.momentum.ultimate_oscillator(df['high'], df['low'], df['close'])
        
        # === TREND INDICATORS ===
        features['macd'] = ta.trend.macd(df['close'])
        features['macd_signal'] = ta.trend.macd_signal(df['close'])
        features['macd_hist'] = ta.trend.macd_diff(df['close'])
        features['ema_8'] = ta.trend.ema_indicator(df['close'], window=8)
        features['ema_21'] = ta.trend.ema_indicator(df['close'], window=21)
        features['ema_50'] = ta.trend.ema_indicator(df['close'], window=50)
        features['sma_20'] = ta.trend.sma_indicator(df['close'], window=20)
        features['adx'] = ta.trend.adx(df['high'], df['low'], df['close'], window=14)
        features['adx_pos'] = ta.trend.adx_pos(df['high'], df['low'], df['close'], window=14)
        features['adx_neg'] = ta.trend.adx_neg(df['high'], df['low'], df['close'], window=14)
        features['cci'] = ta.trend.cci(df['high'], df['low'], df['close'], window=20)
        features['aroon_up'] = ta.trend.aroon_up(high=df['high'], low=df['low'], window=25)
        features['aroon_down'] = ta.trend.aroon_down(high=df['high'], low=df['low'], window=25)
        bb = ta.volatility.BollingerBands(df['close'], window=20, window_dev=2)
        features['bb_upper'] = bb.bollinger_hband()
        features['bb_lower'] = bb.bollinger_lband()
        features['bb_mid'] = bb.bollinger_mavg()
        features['bb_width'] = bb.bollinger_wband()
        features['bb_pct'] = bb.bollinger_pband()
        kc = ta.volatility.KeltnerChannel(df['high'], df['low'], df['close'], window=20)
        features['kc_upper'] = kc.keltner_channel_hband()
        features['kc_lower'] = kc.keltner_channel_lband()
        
        # === VOLUME INDICATORS ===
        features['obv'] = ta.volume.on_balance_volume(df['close'], df['tick_volume'])
        features['vpt'] = ta.volume.volume_price_trend(df['close'], df['tick_volume'])
        features['mfi'] = ta.volume.money_flow_index(df['high'], df['low'], df['close'], df['tick_volume'], window=14)
        
        # === PRICE ACTION FEATURES ===
        features['price_change'] = df['close'].pct_change()
        features['price_change_2'] = df['close'].pct_change(2)
        features['price_change_5'] = df['close'].pct_change(5)
        features['high_low_range'] = (df['high'] - df['low']) / df['close']
        features['body_ratio'] = abs(df['close'] - df['open']) / (df['high'] - df['low'] + 0.0001)
        features['upper_shadow'] = (df['high'] - df[['close', 'open']].max(axis=1)) / (df['high'] - df['low'] + 0.0001)
        features['lower_shadow'] = (df[['close', 'open']].min(axis=1) - df['low']) / (df['high'] - df['low'] + 0.0001)
        
        # === TREND STRENGTH ===
        features['trend_ema'] = (features['ema_8'] - features['ema_21']) / features['ema_21'] * 100
        features['trend_strength'] = abs(features['trend_ema'])
        
        # === MARKET SENTIMENT ===
        features['sentiment'] = np.where(features['ema_8'] > features['ema_21'], 1, -1)
        features['momentum_score'] = (features['rsi'] - 50) / 50
        
        features = features.fillna(method='bfill').fillna(method='ffill').fillna(0)
        
        self.feature_names = features.columns.tolist()
        return features
    
    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """เตรียมข้อมูลสำหรับทุก Models"""
        features = self.prepare_features(df)
        scaled_data = self.scaler.fit_transform(features)
        
        X_seq, X_flat, y = [], [], []
        
        for i in range(self.lookback, len(scaled_data) - 3):
            X_seq.append(scaled_data[i - self.lookback:i])
            X_flat.append(scaled_data[i - 1])  # Last row for RF
            
            # Label: ดูราคา 3 แท่งข้างหน้า
            future_prices = df['close'].iloc[i + 1:i + 4]
            if len(future_prices) > 0:
                avg_future = future_prices.mean()
                current = df['close'].iloc[i]
                price_change = (avg_future - current) / current
                
                if price_change > 0.0005:
                    y.append([1, 0, 0])  # UP
                elif price_change < -0.0005:
                    y.append([0, 1, 0])  # DOWN
                else:
                    y.append([0, 0, 1])  # NEUTRAL
            else:
                 continue
                 
        if len(y) == 0:
             logger.warning(f"⚠️ No valid training labels generated (Threshold 0.0005). Data size: {len(scaled_data)}")
             return np.array([]), np.array([]), np.array([]), np.array([])
             
        X_seq = np.array(X_seq)
        X_flat = np.array(X_flat)
        y = np.array(y)
        y_class = np.argmax(y, axis=1)
        
        return X_seq, X_flat, y, y_class

    
    def train(self, df: pd.DataFrame) -> bool:
        """Train ทุก Models"""
        try:
            if len(df) < self.lookback + 100:
                return False
            
            X_seq, X_flat, y, y_class = self.prepare_data(df)
            
            if len(X_seq) < 100:
                return False
            
            # Split data
            split_idx = int(len(X_seq) * 0.8)
            X_seq_train, X_seq_val = X_seq[:split_idx], X_seq[split_idx:]
            X_flat_train, X_flat_val = X_flat[:split_idx], X_flat[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            y_class_train, y_class_val = y_class[:split_idx], y_class[split_idx:]
            
            early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
            
            # ===== TRAIN LSTM =====
            if self.lstm_model is None:
                self.lstm_model = self.build_lstm_model((X_seq.shape[1], X_seq.shape[2]))
            
            lstm_history = self.lstm_model.fit(
                X_seq_train, y_train,
                epochs=config.lstm_epochs,
                batch_size=32,
                verbose=0,
                validation_data=(X_seq_val, y_val),
                callbacks=[early_stop]
            )
            self.model_scores['lstm'] = max(lstm_history.history.get('val_accuracy', [0])) * 100
            
            # ===== TRAIN GRU =====
            if self.gru_model is None:
                self.gru_model = self.build_gru_model((X_seq.shape[1], X_seq.shape[2]))
            
            gru_history = self.gru_model.fit(
                X_seq_train, y_train,
                epochs=config.lstm_epochs,
                batch_size=32,
                verbose=0,
                validation_data=(X_seq_val, y_val),
                callbacks=[early_stop]
            )
            self.model_scores['gru'] = max(gru_history.history.get('val_accuracy', [0])) * 100
            
            # ===== TRAIN RANDOM FOREST =====
            self.rf_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
            self.rf_model.fit(X_flat_train, y_class_train)
            rf_score = self.rf_model.score(X_flat_val, y_class_val)
            self.model_scores['rf'] = rf_score * 100
            
            # Average accuracy
            self.accuracy_score = np.mean(list(self.model_scores.values()))
            
            self.is_trained = True
            self.last_train_time = datetime.now()
            
            logger.info(f"🧠 Ensemble AI Trained!")
            logger.info(f"   LSTM: {self.model_scores['lstm']:.1f}% | GRU: {self.model_scores['gru']:.1f}% | RF: {self.model_scores['rf']:.1f}%")
            
            return True
            
        except Exception as e:
            logger.error(f"Training error: {e}")
            return False
    
    def predict(self, df: pd.DataFrame) -> Tuple[str, float, Dict]:
        """ทำนายด้วย Ensemble Voting"""
        
        if not self.is_trained:
            return "NEUTRAL", 0.0, {}
        
        try:
            features = self.prepare_features(df)
            scaled = self.scaler.transform(features)
            
            X_seq = scaled[-self.lookback:].reshape(1, self.lookback, -1)
            X_flat = scaled[-1:].reshape(1, -1)
            
            predictions = {}
            confidences = {}
            
            # LSTM Prediction
            lstm_pred = self.lstm_model.predict(X_seq, verbose=0)[0]
            lstm_dir = ["UP", "DOWN", "NEUTRAL"][np.argmax(lstm_pred)]
            predictions['lstm'] = lstm_dir
            confidences['lstm'] = float(np.max(lstm_pred))
            
            # GRU Prediction
            gru_pred = self.gru_model.predict(X_seq, verbose=0)[0]
            gru_dir = ["UP", "DOWN", "NEUTRAL"][np.argmax(gru_pred)]
            predictions['gru'] = gru_dir
            confidences['gru'] = float(np.max(gru_pred))
            
            # Random Forest Prediction
            rf_pred = self.rf_model.predict_proba(X_flat)[0]
            rf_dir = ["UP", "DOWN", "NEUTRAL"][np.argmax(rf_pred)]
            predictions['rf'] = rf_dir
            confidences['rf'] = float(np.max(rf_pred))
            
            # ===== VOTING =====
            votes = {'UP': 0, 'DOWN': 0, 'NEUTRAL': 0}
            weighted_votes = {'UP': 0, 'DOWN': 0, 'NEUTRAL': 0}
            
            for model_name, direction in predictions.items():
                votes[direction] += 1
                weighted_votes[direction] += confidences[model_name] * self.model_scores.get(model_name, 50) / 100
            
            # Final decision
            final_direction = max(weighted_votes.keys(), key=lambda k: weighted_votes[k])
            final_confidence = weighted_votes[final_direction] / sum(weighted_votes.values()) if sum(weighted_votes.values()) > 0 else 0
            
            # Consensus bonus: ถ้า 3 models ทำนายตรงกัน
            if votes[final_direction] == 3:
                final_confidence = min(0.99, final_confidence + 0.15)
            elif votes[final_direction] == 2:
                final_confidence = min(0.90, final_confidence + 0.05)
            
            # Cap at 99% logic
            final_confidence = min(0.99, final_confidence)
            
            # บันทึก
            self.prediction_history.append({
                'time': datetime.now(),
                'direction': final_direction,
                'confidence': final_confidence,
                'price': df['close'].iloc[-1],
                'votes': votes.copy(),
                'predictions': predictions.copy()
            })
            
            if len(self.prediction_history) > 100:
                self.prediction_history = self.prediction_history[-100:]
            
            return final_direction, final_confidence, predictions
            
        except Exception as e:
            return "NEUTRAL", 0.0, {}
    
    def should_retrain(self) -> bool:
        if self.last_train_time is None:
            return True
        return (datetime.now() - self.last_train_time).seconds > self.train_interval
    
    def get_recent_accuracy(self) -> float:
        """คำนวณความแม่นยำจาก Recent Predictions"""
        if len(self.prediction_history) < 10:
            return self.accuracy_score
        
        correct = 0
        total = 0
        
        for i in range(len(self.prediction_history) - 5):
            pred = self.prediction_history[i]
            future = self.prediction_history[min(i + 5, len(self.prediction_history) - 1)]
            
            price_change = (future['price'] - pred['price']) / pred['price']
            
            if pred['direction'] == "UP" and price_change > 0:
                correct += 1
            elif pred['direction'] == "DOWN" and price_change < 0:
                correct += 1
            elif pred['direction'] == "NEUTRAL" and abs(price_change) < 0.0005:
                correct += 1
            
            total += 1
        
        if total == 0:
            return self.accuracy_score
        
        return (correct / total) * 100
    
    def get_market_sentiment(self, df: pd.DataFrame) -> Dict:
        """วิเคราะห์ Market Sentiment"""
        try:
            rsi = df['rsi'].iloc[-1] if 'rsi' in df.columns else 50
            macd = df['macd'].iloc[-1] if 'macd' in df.columns else 0
            macd_signal = df['macd_signal'].iloc[-1] if 'macd_signal' in df.columns else 0
            ema_8 = df['ema_8'].iloc[-1] if 'ema_8' in df.columns else 0
            ema_21 = df['ema_21'].iloc[-1] if 'ema_21' in df.columns else 0
            
            # Sentiment Score (-100 to 100)
            sentiment_score = 0
            
            # RSI contribution
            if rsi > 70:
                sentiment_score -= 30  # Overbought = Bearish
            elif rsi < 30:
                sentiment_score += 30  # Oversold = Bullish
            else:
                sentiment_score += (rsi - 50) * 0.6
            
            # MACD contribution
            if macd > macd_signal:
                sentiment_score += 25
            else:
                sentiment_score -= 25
            
            # EMA contribution
            if ema_8 > ema_21:
                sentiment_score += 20
            else:
                sentiment_score -= 20
            
            # Classify
            if sentiment_score > 30:
                sentiment = "VERY BULLISH"
                emoji = "🟢🟢"
            elif sentiment_score > 10:
                sentiment = "BULLISH"
                emoji = "🟢"
            elif sentiment_score < -30:
                sentiment = "VERY BEARISH"
                emoji = "🔴🔴"
            elif sentiment_score < -10:
                sentiment = "BEARISH"
                emoji = "🔴"
            else:
                sentiment = "NEUTRAL"
                emoji = "🟡"
            
            return {
                'sentiment': sentiment,
                'score': sentiment_score,
                'emoji': emoji
            }
        except:
            return {'sentiment': 'NEUTRAL', 'score': 0, 'emoji': '🟡'}


# Alias for compatibility
LSTMPredictor = EnsembleAIPredictor


# ==============================================================================
# ULTIMATE AI ENSEMBLE - 7 MODELS + RL AGENT
# ==============================================================================

class UltimateEnsemble:
    """
    🧠 Ultimate 7-Model AI Ensemble + Reinforcement Learning:
    1. LSTM - Long Short-Term Memory
    2. GRU - Gated Recurrent Unit
    3. Random Forest - Machine Learning
    4. Transformer - Attention Mechanism
    5. CNN-LSTM - Hybrid Pattern + Sequence
    6. XGBoost - Gradient Boosting
    7. LightGBM - Fast Gradient Boosting
    8. DQN Agent - Reinforcement Learning
    """
    
    def __init__(self, lookback=60):
        self.lookback = lookback
        self.base_ensemble = EnsembleAIPredictor(lookback)
        self.is_trained = False
        self.last_train_time = None
        self.train_interval = 300  # ⚡ RTX 5060: Retrain ทุก 5 นาที
        self.model_scores = {}
        
        # Advanced models (if available)
        self.transformer = None
        self.cnn_lstm = None
        self.xgb_model = None
        self.lgb_model = None
        self.dqn_agent = None
        self.mtf_analyzer = None
        self.sentiment = None
        
        # Initialize advanced models
        if ADVANCED_AI_AVAILABLE:
            try:
                self.transformer = TransformerPredictor(lookback)
                self.cnn_lstm = CNNLSTMPredictor(lookback)
                self.xgb_model = XGBoostPredictor()
                self.lgb_model = LightGBMPredictor()
                self.dqn_agent = DQNAgent(state_size=50)
                # self.mtf_analyzer handled externally
                self.sentiment = SentimentAnalyzer()
                logger.info("🚀 Advanced AI Models initialized!")
            except Exception as e:
                logger.warning(f"⚠️ Some advanced models failed: {e}")
        
        # ===== NEW: Advanced AI v2.0 Models =====
        self.nbeats = None
        self.mamba = None
        self.bayesian = None
        self.informer = None
        
        if ADVANCED_V2_AVAILABLE:
            try:
                self.nbeats = NBeatsPredictor(lookback=lookback)
                self.mamba = MambaPredictor(lookback=lookback)
                self.bayesian = BayesianNNPredictor(lookback=lookback)
                logger.info("🚀 Advanced AI v2.0 initialized! (N-BEATS, Mamba, Bayesian)")
            except Exception as e:
                logger.warning(f"⚠️ Advanced AI v2.0 failed: {e}")
        
        # ===== NEW: Advanced Features =====
        self.feature_engineer = None
        self.fractal = None
        self.order_flow = None
        
        if ADVANCED_FEATURES_AVAILABLE:
            try:
                self.feature_engineer = AdvancedFeatureEngineer()
                self.fractal = FractalAnalyzer()
                self.order_flow = OrderFlowAnalyzer()
                logger.info("📊 Advanced Features initialized! (Fractal, Order Flow)")
            except Exception as e:
                logger.warning(f"⚠️ Advanced Features failed: {e}")
        
        # ===== NEW: Advanced Risk Management =====
        self.risk_manager = None
        self.kelly = None
        
        if ADVANCED_RISK_AVAILABLE:
            try:
                account_info = mt5.account_info()
                initial_balance = account_info.balance if account_info else 1000
                self.risk_manager = AdvancedRiskManager(initial_balance=initial_balance)
                self.kelly = KellyCriterion()
                logger.info("🛡️ Advanced Risk Management initialized! (Kelly, VaR)")
            except Exception as e:
                logger.warning(f"⚠️ Advanced Risk failed: {e}")
    
    def train(self, df: pd.DataFrame) -> bool:
        """Train all available models"""
        try:
            # ===== GPU MEMORY MANAGEMENT =====
            # Clear previous session to free memory
            if DEEP_LEARNING_AVAILABLE:
                try:
                    import tensorflow as tf
                    tf.keras.backend.clear_session()
                    import gc
                    gc.collect()
                except:
                    pass
            
            # Train base ensemble (LSTM, GRU, RF)
            if not self.base_ensemble.train(df):
                return False
            
            self.model_scores.update(self.base_ensemble.model_scores)
            
            # Prepare data for advanced models
            if ADVANCED_AI_AVAILABLE:
                features = self.base_ensemble.prepare_features(df)
                scaled = self.base_ensemble.scaler.fit_transform(features)
                
                X_seq, X_flat, y, y_class = self.base_ensemble.prepare_data(df)
                
                # Train Transformer
                if self.transformer:
                    try:
                        score = self.transformer.train(X_seq, y, epochs=30)
                        self.model_scores['transformer'] = score
                        logger.info(f"   Transformer: {score:.1f}%")
                    except Exception as e:
                        logger.warning(f"   Transformer failed: {e}")
                
                # Train CNN-LSTM
                if self.cnn_lstm:
                    try:
                        score = self.cnn_lstm.train(X_seq, y, epochs=30)
                        self.model_scores['cnn_lstm'] = score
                        logger.info(f"   CNN-LSTM: {score:.1f}%")
                    except Exception as e:
                        logger.warning(f"   CNN-LSTM failed: {e}")
                
                # Train XGBoost
                if self.xgb_model and BOOST_AVAILABLE:
                    try:
                        score = self.xgb_model.train(X_flat, y_class, use_gpu=True)
                        self.model_scores['xgboost'] = score
                        logger.info(f"   XGBoost: {score:.1f}%")
                    except Exception as e:
                        logger.warning(f"   XGBoost failed: {e}")
                
                # Train LightGBM
                if self.lgb_model and BOOST_AVAILABLE:
                    try:
                        score = self.lgb_model.train(X_flat, y_class, use_gpu=True)
                        self.model_scores['lightgbm'] = score
                        logger.info(f"   LightGBM: {score:.1f}%")
                    except Exception as e:
                        logger.warning(f"   LightGBM failed: {e}")
            
            self.is_trained = True
            avg_score = np.mean(list(self.model_scores.values()))
            logger.info(f"🧠 Ultimate Ensemble Trained! Avg: {avg_score:.1f}%")
            
            # ===== NEW: Train Advanced AI v2.0 =====
            if ADVANCED_V2_AVAILABLE:
                try:
                    # Train N-BEATS (Price Forecasting)
                    if self.nbeats:
                        score = self.nbeats.train(df, epochs=50)
                        self.model_scores['nbeats'] = score * 100
                        logger.info(f"   N-BEATS: {score*100:.1f}%")
                    
                    # Note: Mamba and Bayesian require prepared X, y
                    # Skip for now - they'll use inference only
                except Exception as e:
                    logger.warning(f"   Advanced AI v2.0 training skipped: {e}")
            
            return True
            
        except Exception as e:
            logger.error(f"Training error: {e}")
            return False
    
    def predict(self, df: pd.DataFrame) -> Tuple[str, float, Dict]:
        """Get prediction from all models using weighted voting"""
        if not self.is_trained:
            return "NEUTRAL", 0.0, {}
        
        predictions = {}
        confidences = {}
        
        # Base ensemble prediction
        base_dir, base_conf, base_votes = self.base_ensemble.predict(df)
        predictions.update(base_votes)
        for k, v in base_votes.items():
            confidences[k] = self.base_ensemble.model_scores.get(k, 50) / 100
        
        # Advanced model predictions
        if ADVANCED_AI_AVAILABLE:
            try:
                features = self.base_ensemble.prepare_features(df)
                scaled = self.base_ensemble.scaler.transform(features)
                X_seq = scaled[-self.lookback:].reshape(1, self.lookback, -1)
                X_flat = scaled[-1:].reshape(1, -1)
                
                if self.transformer and self.transformer.is_trained:
                    d, c = self.transformer.predict(X_seq)
                    predictions['transformer'] = d
                    confidences['transformer'] = c
                
                if self.cnn_lstm and self.cnn_lstm.is_trained:
                    d, c = self.cnn_lstm.predict(X_seq)
                    predictions['cnn_lstm'] = d
                    confidences['cnn_lstm'] = c
                
                if self.xgb_model and self.xgb_model.is_trained:
                    d, c = self.xgb_model.predict(X_flat)
                    predictions['xgboost'] = d
                    confidences['xgboost'] = c
                
                if self.lgb_model and self.lgb_model.is_trained:
                    d, c = self.lgb_model.predict(X_flat)
                    predictions['lightgbm'] = d
                    confidences['lightgbm'] = c
                    
            except Exception as e:
                pass  # Use base ensemble only
        
        # ===== NEW: Advanced AI v2.0 Predictions =====
        if ADVANCED_V2_AVAILABLE:
            try:
                # N-BEATS prediction
                if self.nbeats and self.nbeats.is_trained:
                    result = self.nbeats.predict(df)
                    predictions['nbeats'] = result.get('direction', 'NEUTRAL')
                    confidences['nbeats'] = result.get('confidence', 0.5)
                
                # Bayesian NN (with uncertainty)
                if self.bayesian and self.bayesian.is_trained:
                    features = self.base_ensemble.prepare_features(df)
                    scaled = self.base_ensemble.scaler.transform(features)
                    X_seq = scaled[-self.lookback:].reshape(1, self.lookback, -1)
                    
                    result = self.bayesian.predict_with_uncertainty(X_seq)
                    predictions['bayesian'] = result.get('direction', 'NEUTRAL')
                    # Bayesian confidence is adjusted for uncertainty
                    confidences['bayesian'] = result.get('confidence', 0.5)
                    
            except Exception as e:
                pass
        
        # Weighted voting
        votes = {'UP': 0, 'DOWN': 0, 'NEUTRAL': 0}
        for model, direction in predictions.items():
            weight = self.model_scores.get(model, 50) / 100
            
            # Slightly penalize Neutral to encourage directional trades if close
            if direction == "NEUTRAL":
                weight *= 0.95 
                
            votes[direction] += weight * confidences.get(model, 0.5)
        
        final_direction = max(votes.keys(), key=lambda k: votes[k])
        total = sum(votes.values())
        final_confidence = votes[final_direction] / total if total > 0 else 0
        
        # Realism Clamp (99% max)
        final_confidence = min(0.99, final_confidence)
        
        return final_direction, final_confidence, predictions
    
    def should_retrain(self) -> bool:
        return self.base_ensemble.should_retrain()
    
    def get_recent_accuracy(self) -> float:
        return self.base_ensemble.get_recent_accuracy()
    
    def get_market_sentiment(self, df: pd.DataFrame) -> Dict:
        return self.base_ensemble.get_market_sentiment(df)
    
    # ===== NEW: Advanced Analysis Methods =====
    
    def get_market_complexity(self, df: pd.DataFrame) -> Dict:
        """Get market complexity using Fractal Analysis"""
        if self.fractal and ADVANCED_FEATURES_AVAILABLE:
            try:
                close = df['close'].values[-100:]
                return self.fractal.extract_all(close)
            except:
                pass
        return {'hurst_exponent': 0.5, 'is_trending': False}
    
    def get_order_flow_analysis(self, df: pd.DataFrame) -> Dict:
        """Get order flow analysis (Buy/Sell Pressure)"""
        if self.order_flow and ADVANCED_FEATURES_AVAILABLE:
            try:
                return self.order_flow.calculate_buy_sell_pressure(df)
            except:
                pass
        return {'buy_pressure': 0.5, 'sell_pressure': 0.5}
    
    def get_optimal_lot(self, base_lot: float, direction: str, df: pd.DataFrame = None) -> Dict:
        """Get optimal lot size using Kelly Criterion and Advanced Risk"""
        if self.risk_manager and ADVANCED_RISK_AVAILABLE:
            try:
                return self.risk_manager.calculate_optimal_lot(base_lot, direction, df)
            except:
                pass
        return {'base_lot': base_lot, 'final_lot': base_lot, 'total_adjustment': 1.0}
    
    def record_trade_result(self, win: bool, profit_pct: float, loss_pct: float = None):
        """Record trade result for Kelly Criterion"""
        if self.kelly and ADVANCED_RISK_AVAILABLE:
            self.kelly.add_trade(win, profit_pct, loss_pct)
    
    def get_risk_summary(self, df: pd.DataFrame = None) -> Dict:
        """Get comprehensive risk summary"""
        if self.risk_manager and ADVANCED_RISK_AVAILABLE:
            try:
                return self.risk_manager.get_risk_summary(df)
            except:
                pass
        return {'can_trade': True, 'current_drawdown_pct': 0}
    
    def get_nbeats_forecast(self, df: pd.DataFrame) -> Dict:
        """Get N-BEATS price forecast"""
        if self.nbeats and ADVANCED_V2_AVAILABLE and self.nbeats.is_trained:
            try:
                return self.nbeats.predict(df)
            except:
                pass
        return {'prices': [], 'direction': 'NEUTRAL', 'confidence': 0}


# ==============================================================================
# MT5 CONNECTION
# ==============================================================================

def connect_mt5() -> bool:
    """เชื่อมต่อ MT5"""
    global trade_logger, entry_type_tracker, trade_result_learner, continuous_accuracy_tracker
    
    if not mt5.initialize():
        logger.error(f"MT5 initialize failed: {mt5.last_error()}")
        return False
    
    account_info = mt5.account_info()
    if account_info is None:
        logger.error("Failed to get account info")
        return False
    
    # Initialize Trade Logger
    trade_logger = TradeLogger(config.log_file, config.stats_file)
    trade_logger.set_starting_balance(account_info.balance)
    
    # Initialize Entry Type Tracker
    entry_type_tracker = EntryTypeTracker("entry_type_stats.json")
    logger.info(f"📊 Entry Type Tracker initialized")
    
    # Initialize Trade Result Learner (Full Learning System)
    trade_result_learner = TradeResultLearner(max_buffer_size=50)
    logger.info(f"🧠 Full Learning System initialized (will learn from trade results)")
    
    # Initialize Continuous Accuracy Tracker
    continuous_accuracy_tracker = ContinuousAccuracyTracker()
    logger.info(f"📈 Continuous Accuracy Tracker initialized")
    
    logger.info(f"✅ Connected to MT5")
    logger.info(f"   Account: {account_info.login}")
    logger.info(f"   Balance: ${account_info.balance:.2f}")
    logger.info(f"   Leverage: 1:{account_info.leverage}")
    logger.info(f"   Server: {account_info.server}")
    return True


# ==============================================================================
# RISK MANAGEMENT FUNCTIONS
# ==============================================================================

def get_account_info() -> Dict:
    """ดึงข้อมูลบัญชี"""
    account = mt5.account_info()
    if account is None:
        return {}
    
    return {
        'balance': account.balance,
        'equity': account.equity,
        'margin': account.margin,
        'free_margin': account.margin_free,
        'margin_level': account.margin_level if account.margin > 0 else 0,
        'profit': account.profit,
        'leverage': account.leverage
    }


def calculate_dynamic_lot_size(sl_pips: float, adx: float = None, atr_z: float = None) -> float:
    """คำนวณ Lot Size ตาม Risk % ของ Balance + Trend/Volatility Adjustment"""
    
    if not config.use_dynamic_lot:
        return config.lot_size
    
    account = get_account_info()
    if not account:
        return config.min_lot_size
    
    balance = account['balance']
    
    # Risk amount = Balance * Risk%
    risk_amount = balance * (config.risk_per_trade_percent / 100)
    
    # สำหรับ Gold (XAUUSD): 1 pip = $0.01 per 0.01 lot (micro lot)
    # pip_value = lot_size * 0.01 * 100 = lot_size * 1
    # simplified: pip_value per 0.01 lot ≈ $0.01
    
    symbol_info = mt5.symbol_info(config.symbol)
    if symbol_info is None:
        return config.min_lot_size
    
    # Contract size for Gold is usually 100
    contract_size = symbol_info.trade_contract_size
    tick_value = symbol_info.trade_tick_value
    tick_size = symbol_info.trade_tick_size
    
    if sl_pips <= 0 or tick_size <= 0:
        return config.min_lot_size
    
    # Calculate pip value
    pip_value_per_lot = (tick_value / tick_size) * symbol_info.point
    
    if pip_value_per_lot <= 0:
        return config.min_lot_size
    
    # Lot size = Risk Amount / (SL pips * pip value per lot)
    calculated_lot = risk_amount / (sl_pips * pip_value_per_lot)
    
    # ===== TREND/VOLATILITY ADJUSTMENT =====
    lot_adjustment = 1.0
    if adx is not None and atr_z is not None:
        # Strong trend (ADX > 35) → ไม่ลด lot แม้ volatility สูง
        if adx > 35:
            # Strong trend → ใช้ lot ปกติหรือเพิ่มเล็กน้อย
            if atr_z > 2:
                lot_adjustment = 1.0  # ไม่ลด lot ใน strong trend + high volatility
            elif atr_z > 1.5:
                lot_adjustment = 1.05  # เพิ่มเล็กน้อย
            else:
                lot_adjustment = 1.0
        else:
            # ไม่มี strong trend + high volatility → ลด lot 20%
            if atr_z > 2:
                lot_adjustment = 0.8  # ลด lot 20%
            elif atr_z > 1.5:
                lot_adjustment = 0.9  # ลด lot 10%
            else:
                lot_adjustment = 1.0
    
    calculated_lot = calculated_lot * lot_adjustment
    
    # Round to step
    lot_step = symbol_info.volume_step
    calculated_lot = round(calculated_lot / lot_step) * lot_step
    
    # Clamp to min/max
    calculated_lot = max(config.min_lot_size, min(config.max_lot_size, calculated_lot))
    
    return round(calculated_lot, 2)


def check_spread() -> Tuple[bool, float]:
    """ตรวจสอบ Spread"""
    if not config.use_spread_filter:
        return True, 0.0
    
    symbol_info = mt5.symbol_info(config.symbol)
    if symbol_info is None:
        return False, 0.0
    
    spread = symbol_info.spread
    spread_ok = spread <= config.max_spread_points
    
    return spread_ok, spread


def check_daily_loss_limit() -> Tuple[bool, float]:
    """ตรวจสอบ Daily Loss Limit"""
    if not config.use_daily_loss_limit or trade_logger is None:
        return True, 0.0
    
    account = get_account_info()
    if not account:
        return True, 0.0
    
    daily_pnl = trade_logger.get_daily_pnl()
    starting_balance = trade_logger.starting_balance
    
    if starting_balance <= 0:
        starting_balance = account['balance']
    
    # รวม Unrealized P/L ด้วย
    daily_pnl += account['profit']
    
    loss_percent = abs(min(0, daily_pnl)) / starting_balance * 100
    
    if loss_percent >= config.max_daily_loss_percent:
        return False, loss_percent
    
    return True, loss_percent


def check_max_drawdown() -> Tuple[bool, float]:
    """ตรวจสอบ Maximum Drawdown"""
    if not config.use_max_drawdown or trade_logger is None:
        return True, 0.0
    
    account = get_account_info()
    if not account:
        return True, 0.0
    
    starting_balance = trade_logger.starting_balance
    current_equity = account['equity']
    
    if starting_balance <= 0:
        return True, 0.0
    
    drawdown_percent = (starting_balance - current_equity) / starting_balance * 100
    
    if drawdown_percent >= config.max_drawdown_percent:
        return False, drawdown_percent
    
    return True, max(0, drawdown_percent)


def check_min_balance() -> Tuple[bool, float]:
    """ตรวจสอบ Minimum Balance"""
    account = get_account_info()
    if not account:
        return False, 0.0
    
    balance = account['balance']
    
    if balance < config.min_balance_to_trade:
        return False, balance
    
    return True, balance


def can_trade() -> Tuple[bool, str]:
    """ตรวจสอบว่าสามารถเทรดได้หรือไม่"""
    
    # Check Balance
    balance_ok, balance = check_min_balance()
    if not balance_ok:
        return False, f"⚠️ Balance too low: ${balance:.2f} (min: ${config.min_balance_to_trade})"
    
    # Check Spread
    spread_ok, spread = check_spread()
    if not spread_ok:
        return False, f"⚠️ Spread too high: {spread:.0f} pts (max: {config.max_spread_points})"
    
    # Check Daily Loss
    daily_ok, daily_loss = check_daily_loss_limit()
    if not daily_ok:
        return False, f"🛑 Daily loss limit reached: {daily_loss:.1f}% (max: {config.max_daily_loss_percent}%)"
    
    # Check Drawdown
    dd_ok, dd = check_max_drawdown()
    if not dd_ok:
        return False, f"🛑 Max drawdown reached: {dd:.1f}% (max: {config.max_drawdown_percent}%)"
    
    return True, "✅ Trading enabled"


def get_candles(symbol: str, timeframe: int, count: int = 500) -> Optional[pd.DataFrame]:
    """ดึงข้อมูลแท่งเทียน"""
    key = (symbol, timeframe, count)
    now_ts = time_module.time()
    if key in _CANDLE_CACHE:
        ts, cached = _CANDLE_CACHE[key]
        if now_ts - ts < _CACHE_TTL_SECONDS:
            return cached.copy()
    
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if rates is None or len(rates) == 0:
        return None
    
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    _CANDLE_CACHE[key] = (now_ts, df)
    return df.copy()


def get_current_price(symbol: str) -> Tuple[float, float]:
    """ดึงราคาปัจจุบัน (bid, ask)"""
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return 0.0, 0.0
    return tick.bid, tick.ask


# ==============================================================================
# TECHNICAL INDICATORS
# ==============================================================================

def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณ Indicators ทั้งหมด"""
    
    # ATR
    df['atr'] = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=config.atr_length)
    df['atr_sma'] = df['atr'].rolling(50).mean()
    
    # RSI
    df['rsi'] = ta.momentum.rsi(df['close'], window=config.rsi_length)
    
    # Volume SMA
    df['volume_sma'] = df['tick_volume'].rolling(config.volume_sma_length).mean()
    
    # MACD
    macd = ta.trend.MACD(df['close'], window_slow=26, window_fast=12, window_sign=9)
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['macd_hist'] = macd.macd_diff()
    
    # EMA for Trend
    df['ema_8'] = ta.trend.ema_indicator(df['close'], window=8)
    df['ema_21'] = ta.trend.ema_indicator(df['close'], window=21)
    df['ema_50'] = ta.trend.ema_indicator(df['close'], window=50)
    
    # Candle Properties
    df['body_size'] = abs(df['close'] - df['open'])
    df['candle_range'] = df['high'] - df['low']
    df['upper_wick'] = df['high'] - df[['close', 'open']].max(axis=1)
    df['lower_wick'] = df[['close', 'open']].min(axis=1) - df['low']
    df['is_bullish'] = df['close'] > df['open']
    df['is_bearish'] = df['close'] < df['open']
    
    # Strong Candle (ผ่อนปรนลง)
    df['is_strong_bull'] = df['is_bullish'] & (df['body_size'] > df['candle_range'] * 0.4)
    df['is_strong_bear'] = df['is_bearish'] & (df['body_size'] > df['candle_range'] * 0.4)
    
    # Rejection Candle
    df['bull_rejection'] = (df['lower_wick'] > df['body_size'] * 0.8) & df['is_bullish']
    df['bear_rejection'] = (df['upper_wick'] > df['body_size'] * 0.8) & df['is_bearish']
    
    # Engulfing Pattern
    df['bull_engulf'] = (df['is_bullish'] & 
                         df['is_bearish'].shift(1) & 
                         (df['close'] > df['open'].shift(1)) &
                         (df['open'] < df['close'].shift(1)))
    df['bear_engulf'] = (df['is_bearish'] & 
                         df['is_bullish'].shift(1) & 
                         (df['close'] < df['open'].shift(1)) &
                         (df['open'] > df['close'].shift(1)))
    
    # Create String 'candle_pattern' for Signal Logic
    df['candle_pattern'] = "NONE"
    
    # Vectorized assignment is faster
    df.loc[df['bull_rejection'], 'candle_pattern'] = "Hammer"
    df.loc[df['bear_rejection'], 'candle_pattern'] = "Shooting Star"
    df.loc[df['bull_engulf'], 'candle_pattern'] = "Bullish Engulfing"
    df.loc[df['bear_engulf'], 'candle_pattern'] = "Bearish Engulfing"

    return df


# ==============================================================================
# SMC ANALYSIS - ORDER BLOCKS
# ==============================================================================

def find_order_blocks(df: pd.DataFrame) -> Tuple[List[Dict], List[Dict]]:
    """หา Order Blocks (Bull & Bear)"""
    bull_obs = []
    bear_obs = []
    
    vol_mean = df['tick_volume'].mean()
    
    for i in range(3, min(config.ob_lookback, len(df) - 1)):
        idx = -i
        
        try:
            # Bullish Order Block
            if (df['is_bearish'].iloc[idx - 1] and
                df['is_bullish'].iloc[idx] and
                df['close'].iloc[idx] > df['high'].iloc[idx - 1] and
                df['tick_volume'].iloc[idx] > vol_mean):
                
                bull_obs.append({
                    'top': df['high'].iloc[idx - 1],
                    'bottom': df['low'].iloc[idx - 1],
                    'time': df.index[idx - 1],
                    'strength': min(3, int(df['tick_volume'].iloc[idx] / vol_mean))
                })
            
            # Bearish Order Block
            if (df['is_bullish'].iloc[idx - 1] and
                df['is_bearish'].iloc[idx] and
                df['close'].iloc[idx] < df['low'].iloc[idx - 1] and
                df['tick_volume'].iloc[idx] > vol_mean):
                
                bear_obs.append({
                    'top': df['high'].iloc[idx - 1],
                    'bottom': df['low'].iloc[idx - 1],
                    'time': df.index[idx - 1],
                    'strength': min(3, int(df['tick_volume'].iloc[idx] / vol_mean))
                })
                
        except:
            continue
    
    return bull_obs[:5], bear_obs[:5]


# ==============================================================================
# SMC ANALYSIS - FAIR VALUE GAP (FVG)
# ==============================================================================

def find_fvg(df: pd.DataFrame) -> Tuple[List[Dict], List[Dict]]:
    """หา Fair Value Gaps (Bull & Bear)"""
    bull_fvgs = []
    bear_fvgs = []
    
    atr = df['atr'].iloc[-1] if 'atr' in df.columns else 1.0
    min_gap = atr * config.fvg_min_size
    
    for i in range(2, min(config.fvg_lookback, len(df) - 1)):
        idx = -i
        
        try:
            # Bullish FVG
            if df['low'].iloc[idx] > df['high'].iloc[idx - 2]:
                gap_size = df['low'].iloc[idx] - df['high'].iloc[idx - 2]
                if gap_size >= min_gap:
                    bull_fvgs.append({
                        'top': df['low'].iloc[idx],
                        'bottom': df['high'].iloc[idx - 2],
                        'time': df.index[idx - 1],
                        'size': gap_size
                    })
            
            # Bearish FVG
            if df['high'].iloc[idx] < df['low'].iloc[idx - 2]:
                gap_size = df['low'].iloc[idx - 2] - df['high'].iloc[idx]
                if gap_size >= min_gap:
                    bear_fvgs.append({
                        'top': df['low'].iloc[idx - 2],
                        'bottom': df['high'].iloc[idx],
                        'time': df.index[idx - 1],
                        'size': gap_size
                    })
                    
        except:
            continue
    
    return bull_fvgs[:5], bear_fvgs[:5]


# ==============================================================================
# SMC ANALYSIS - FIBONACCI OTE ZONE
# ==============================================================================

def get_ote_zone(df: pd.DataFrame) -> Tuple[float, float, float, float]:
    """คำนวณ Fibonacci OTE Zone (0.618 - 0.786)"""
    lookback = config.fib_lookback
    
    high = df['high'].tail(lookback).max()
    low = df['low'].tail(lookback).min()
    range_val = high - low
    
    fib_618_up = high - range_val * 0.618
    fib_786_up = high - range_val * 0.786
    
    fib_618_down = low + range_val * 0.618
    fib_786_down = low + range_val * 0.786
    
    return fib_618_up, fib_786_up, fib_618_down, fib_786_down


def is_in_buy_ote(price: float, df: pd.DataFrame) -> bool:
    """ตรวจสอบว่าราคาอยู่ใน OTE Zone สำหรับ Buy"""
    fib_618_up, fib_786_up, _, _ = get_ote_zone(df)
    return fib_786_up <= price <= fib_618_up


def is_in_sell_ote(price: float, df: pd.DataFrame) -> bool:
    """ตรวจสอบว่าราคาอยู่ใน OTE Zone สำหรับ Sell"""
    _, _, fib_618_down, fib_786_down = get_ote_zone(df)
    return fib_618_down <= price <= fib_786_down


# ==============================================================================
# SMC ANALYSIS - LIQUIDITY SWEEP
# ==============================================================================

def detect_liquidity_sweep(df: pd.DataFrame) -> Tuple[bool, bool]:
    """ตรวจจับ Liquidity Sweep"""
    
    buy_sweep = False
    sell_sweep = False
    
    lookback = 20
    
    try:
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
            
    except:
        pass
    
    return buy_sweep, sell_sweep

# ==============================================================================
# SMC ANALYSIS - SWING POINTS & STRUCTURE
# ==============================================================================

def find_swing_points(df: pd.DataFrame) -> Tuple[Optional[float], Optional[float]]:
    """หา Swing High/Low"""
    left = config.pivot_left_bars
    right = config.pivot_right_bars
    
    swing_high = None
    swing_low = None
    
    for i in range(len(df) - right - 1, left, -1):
        if swing_high is None:
            is_swing_high = True
            for j in range(1, left + 1):
                if df['high'].iloc[i] <= df['high'].iloc[i - j]:
                    is_swing_high = False
                    break
            for j in range(1, right + 1):
                if df['high'].iloc[i] <= df['high'].iloc[i + j]:
                    is_swing_high = False
                    break
            if is_swing_high:
                swing_high = df['high'].iloc[i]
        
        if swing_low is None:
            is_swing_low = True
            for j in range(1, left + 1):
                if df['low'].iloc[i] >= df['low'].iloc[i - j]:
                    is_swing_low = False
                    break
            for j in range(1, right + 1):
                if df['low'].iloc[i] >= df['low'].iloc[i + j]:
                    is_swing_low = False
                    break
            if is_swing_low:
                swing_low = df['low'].iloc[i]
        
        if swing_high is not None and swing_low is not None:
            break
    
    return swing_high, swing_low


def get_market_structure(df: pd.DataFrame, swing_high: float, swing_low: float) -> str:
    """วิเคราะห์ Market Structure"""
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


def get_premium_discount(df: pd.DataFrame) -> str:
    """วิเคราะห์ Premium/Discount Zone"""
    lookback = 50
    high = df['high'].tail(lookback).max()
    low = df['low'].tail(lookback).min()
    mid = (high + low) / 2
    current = df['close'].iloc[-1]
    
    if current > mid:
        return "PREMIUM"
    else:
        return "DISCOUNT"


# ==============================================================================
# SMC ANALYSIS - DEMAND/SUPPLY ZONES
# ==============================================================================

def find_demand_zones(df: pd.DataFrame, lookback: int = 50) -> List[Dict]:
    """หา Demand Zones (แนวรับที่ราคาเด้งขึ้น)"""
    demand_zones = []
    
    try:
        for i in range(lookback, len(df) - 3):
            # Demand Zone: ราคาลงมาแล้วเด้งขึ้นแรง
            if (df['close'].iloc[i] < df['open'].iloc[i] and  # แท่งลง
                df['close'].iloc[i+1] > df['open'].iloc[i+1] and  # แท่งขึ้น
                df['close'].iloc[i+1] > df['high'].iloc[i] and  # ปิดเหนือ high ก่อนหน้า
                df['close'].iloc[i+2] > df['close'].iloc[i+1]):  # ยืนยันขึ้นต่อ
                
                zone = {
                    'type': 'DEMAND',
                    'high': df['open'].iloc[i],
                    'low': df['low'].iloc[i],
                    'index': i,
                    'strength': abs(df['close'].iloc[i+1] - df['low'].iloc[i])
                }
                demand_zones.append(zone)
        
        # เก็บแค่ 5 zones ล่าสุด
        demand_zones = sorted(demand_zones, key=lambda x: x['index'], reverse=True)[:5]
        
    except Exception as e:
        logger.debug(f"Error finding demand zones: {e}")
    
    return demand_zones


def find_supply_zones(df: pd.DataFrame, lookback: int = 50) -> List[Dict]:
    """หา Supply Zones (แนวต้านที่ราคาเด้งลง)"""
    supply_zones = []
    
    try:
        for i in range(lookback, len(df) - 3):
            # Supply Zone: ราคาขึ้นมาแล้วเด้งลงแรง
            if (df['close'].iloc[i] > df['open'].iloc[i] and  # แท่งขึ้น
                df['close'].iloc[i+1] < df['open'].iloc[i+1] and  # แท่งลง
                df['close'].iloc[i+1] < df['low'].iloc[i] and  # ปิดต่ำกว่า low ก่อนหน้า
                df['close'].iloc[i+2] < df['close'].iloc[i+1]):  # ยืนยันลงต่อ
                
                zone = {
                    'type': 'SUPPLY',
                    'high': df['high'].iloc[i],
                    'low': df['open'].iloc[i],
                    'index': i,
                    'strength': abs(df['high'].iloc[i] - df['close'].iloc[i+1])
                }
                supply_zones.append(zone)
        
        # เก็บแค่ 5 zones ล่าสุด
        supply_zones = sorted(supply_zones, key=lambda x: x['index'], reverse=True)[:5]
        
    except Exception as e:
        logger.debug(f"Error finding supply zones: {e}")
    
    return supply_zones


def is_in_demand_zone(price: float, df: pd.DataFrame) -> Tuple[bool, Optional[Dict]]:
    """ตรวจสอบว่าราคาอยู่ใน Demand Zone หรือไม่"""
    demand_zones = find_demand_zones(df)
    
    for zone in demand_zones:
        if zone['low'] <= price <= zone['high']:
            return True, zone
    
    return False, None


def is_in_supply_zone(price: float, df: pd.DataFrame) -> Tuple[bool, Optional[Dict]]:
    """ตรวจสอบว่าราคาอยู่ใน Supply Zone หรือไม่"""
    supply_zones = find_supply_zones(df)
    
    for zone in supply_zones:
        if zone['low'] <= price <= zone['high']:
            return True, zone
    
    return False, None


# ==============================================================================
# SMC ANALYSIS - SUPPORT/RESISTANCE
# ==============================================================================

def find_support_resistance(df: pd.DataFrame, lookback: int = 100, sensitivity: float = 0.5) -> Dict:
    """หาแนวรับแนวต้านจาก Pivot Points และ Price Action"""
    
    supports = []
    resistances = []
    
    try:
        highs = df['high'].tail(lookback).values
        lows = df['low'].tail(lookback).values
        closes = df['close'].tail(lookback).values
        
        # หา Local Highs (Resistance)
        for i in range(2, len(highs) - 2):
            if highs[i] > highs[i-1] and highs[i] > highs[i-2] and \
               highs[i] > highs[i+1] and highs[i] > highs[i+2]:
                resistances.append(highs[i])
        
        # หา Local Lows (Support)
        for i in range(2, len(lows) - 2):
            if lows[i] < lows[i-1] and lows[i] < lows[i-2] and \
               lows[i] < lows[i+1] and lows[i] < lows[i+2]:
                supports.append(lows[i])
        
        # Cluster ใกล้เคียงกัน
        current_price = closes[-1]
        atr = df['atr'].iloc[-1] if 'atr' in df.columns else (max(highs) - min(lows)) / 10
        
        # Filter และ sort
        supports = sorted(set([s for s in supports if s < current_price]), reverse=True)[:5]
        resistances = sorted(set([r for r in resistances if r > current_price]))[:5]
        
    except Exception as e:
        logger.debug(f"Error finding S/R: {e}")
    
    return {
        'supports': supports,
        'resistances': resistances,
        'nearest_support': supports[0] if supports else None,
        'nearest_resistance': resistances[0] if resistances else None
    }


def get_sr_levels(df: pd.DataFrame) -> Dict:
    """ดึงระดับ Support/Resistance หลัก"""
    sr = find_support_resistance(df)
    current = df['close'].iloc[-1]
    
    return {
        's1': sr['nearest_support'],
        's2': sr['supports'][1] if len(sr['supports']) > 1 else None,
        's3': sr['supports'][2] if len(sr['supports']) > 2 else None,
        'r1': sr['nearest_resistance'],
        'r2': sr['resistances'][1] if len(sr['resistances']) > 1 else None,
        'r3': sr['resistances'][2] if len(sr['resistances']) > 2 else None,
        'current': current
    }


def check_resistance_blocking(df: pd.DataFrame, entry_price: float, direction: str, atr_multiplier: float = 1.8) -> Tuple[bool, Optional[str]]:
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
        sr_levels = get_sr_levels(df)
        threshold_distance = current_atr * atr_multiplier
        
        if direction == "BUY":
            # สำหรับ BUY: ตรวจสอบ resistance levels
            if sr_levels.get('r1') is not None and sr_levels['r1'] > entry_price:
                dist_to_r1 = sr_levels['r1'] - entry_price
                if dist_to_r1 <= threshold_distance:
                    return True, f"Resistance R1 at {sr_levels['r1']:.2f} is too close ({dist_to_r1:.2f} points, threshold: {threshold_distance:.2f})"
            
            # ตรวจสอบ R2, R3 ด้วย (เข้มงวดกว่า)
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
            
            # ตรวจสอบ S2, S3 ด้วย (เข้มงวดกว่า)
            for level_name in ['s2', 's3']:
                if sr_levels.get(level_name) is not None and sr_levels[level_name] < entry_price:
                    dist_to_sup = entry_price - sr_levels[level_name]
                    if dist_to_sup <= threshold_distance * 0.8:  # S2/S3 ใช้ threshold ที่เข้มงวดกว่า
                        return True, f"Support {level_name.upper()} at {sr_levels[level_name]:.2f} is too close ({dist_to_sup:.2f} points)"
        
        return False, None
        
    except Exception as e:
        logger.debug(f"Error checking resistance/support blocking: {e}")
        return False, None


# ==============================================================================
# SMC ANALYSIS - BOS/CHoCH (Break of Structure / Change of Character)
# ==============================================================================

def detect_bos(df: pd.DataFrame, lookback: int = 20) -> Dict:
    """ตรวจจับ Break of Structure (BOS)"""
    
    result = {
        'bos_up': False,
        'bos_down': False,
        'level': None,
        'index': None
    }
    
    try:
        # หา Swing High/Low ล่าสุด
        swing_high = df['high'].tail(lookback).max()
        swing_low = df['low'].tail(lookback).min()
        
        current_close = df['close'].iloc[-1]
        prev_close = df['close'].iloc[-2]
        
        # BOS UP: ราคาทะลุ Swing High
        if current_close > swing_high and prev_close <= swing_high:
            result['bos_up'] = True
            result['level'] = swing_high
            result['index'] = len(df) - 1
        
        # BOS DOWN: ราคาทะลุ Swing Low
        elif current_close < swing_low and prev_close >= swing_low:
            result['bos_down'] = True
            result['level'] = swing_low
            result['index'] = len(df) - 1
            
    except Exception as e:
        logger.debug(f"Error detecting BOS: {e}")
    
    return result


def detect_choch(df: pd.DataFrame, lookback: int = 30) -> Dict:
    """ตรวจจับ Change of Character (CHoCH) - เปลี่ยนทิศทาง"""
    
    result = {
        'choch_bullish': False,  # เปลี่ยนจากขาลงเป็นขาขึ้น
        'choch_bearish': False,  # เปลี่ยนจากขาขึ้นเป็นขาลง
        'prev_trend': None,
        'new_trend': None
    }
    
    try:
        # คำนวณ trend จาก EMA
        ema20 = df['ema20'].iloc[-lookback:] if 'ema20' in df.columns else df['close'].ewm(span=20).mean().iloc[-lookback:]
        ema50 = df['ema50'].iloc[-lookback:] if 'ema50' in df.columns else df['close'].ewm(span=50).mean().iloc[-lookback:]
        
        # Trend ก่อนหน้า (10 แท่งก่อน)
        prev_ema20 = ema20.iloc[-15:-5].mean()
        prev_ema50 = ema50.iloc[-15:-5].mean()
        prev_trend = "UP" if prev_ema20 > prev_ema50 else "DOWN"
        
        # Trend ปัจจุบัน (5 แท่งล่าสุด)
        curr_ema20 = ema20.iloc[-5:].mean()
        curr_ema50 = ema50.iloc[-5:].mean()
        curr_trend = "UP" if curr_ema20 > curr_ema50 else "DOWN"
        
        result['prev_trend'] = prev_trend
        result['new_trend'] = curr_trend
        
        # CHoCH เกิดขึ้นเมื่อ trend เปลี่ยน
        if prev_trend == "DOWN" and curr_trend == "UP":
            result['choch_bullish'] = True
        elif prev_trend == "UP" and curr_trend == "DOWN":
            result['choch_bearish'] = True
            
    except Exception as e:
        logger.debug(f"Error detecting CHoCH: {e}")
    
    return result


def get_structure_analysis(df: pd.DataFrame) -> Dict:
    """วิเคราะห์โครงสร้างตลาดแบบครบ"""
    
    bos = detect_bos(df)
    choch = detect_choch(df)
    swing_high, swing_low = find_swing_points(df)
    
    # สรุป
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


# ==============================================================================
# TRADINGVIEW INTEGRATION
# ==============================================================================

def get_tradingview_analysis(symbol: str = "XAUUSD") -> Dict:
    """ดึงข้อมูล Technical Analysis จาก TradingView"""
    
    result = {
        'available': False,
        'recommendation': 'NEUTRAL',
        'buy_signals': 0,
        'sell_signals': 0,
        'neutral_signals': 0,
        'indicators': {}
    }
    
    try:
        from tradingview_ta import TA_Handler, Interval
        
        handler = TA_Handler(
            symbol=symbol,
            screener="cfd",
            exchange="TVC",
            interval=Interval.INTERVAL_5_MINUTES
        )
        
        analysis = handler.get_analysis()
        
        result['available'] = True
        result['recommendation'] = analysis.summary['RECOMMENDATION']
        result['buy_signals'] = analysis.summary['BUY']
        result['sell_signals'] = analysis.summary['SELL']
        result['neutral_signals'] = analysis.summary['NEUTRAL']
        
        # บาง Indicators ที่สำคัญ
        result['indicators'] = {
            'rsi': analysis.indicators.get('RSI', 0),
            'macd': analysis.indicators.get('MACD.macd', 0),
            'macd_signal': analysis.indicators.get('MACD.signal', 0),
            'ema20': analysis.indicators.get('EMA20', 0),
            'ema50': analysis.indicators.get('EMA50', 0),
            'ema200': analysis.indicators.get('EMA200', 0),
            'bb_upper': analysis.indicators.get('BB.upper', 0),
            'bb_lower': analysis.indicators.get('BB.lower', 0),
            'adx': analysis.indicators.get('ADX', 0),
            'atr': analysis.indicators.get('ATR', 0),
            'stoch_k': analysis.indicators.get('Stoch.K', 0),
            'stoch_d': analysis.indicators.get('Stoch.D', 0),
            'cci': analysis.indicators.get('CCI20', 0),
            'williams_r': analysis.indicators.get('W.R', 0),
            'pivot': analysis.indicators.get('Pivot.M.Classic.Middle', 0),
            'pivot_r1': analysis.indicators.get('Pivot.M.Classic.R1', 0),
            'pivot_s1': analysis.indicators.get('Pivot.M.Classic.S1', 0),
        }
        
        logger.debug(f"TradingView: {result['recommendation']} (B:{result['buy_signals']} S:{result['sell_signals']})")
        
    except ImportError:
        logger.debug("tradingview-ta not installed. Run: pip install tradingview-ta")
    except Exception as e:
        logger.debug(f"TradingView error: {e}")
    
    return result


def get_tv_recommendation() -> str:
    """ดึง recommendation จาก TradingView แบบง่าย"""
    tv = get_tradingview_analysis()
    if tv['available']:
        return tv['recommendation']
    return "NEUTRAL"


def should_trade_with_tv(direction: str) -> bool:
    """ตรวจสอบว่า TradingView สนับสนุนทิศทางหรือไม่"""
    tv = get_tradingview_analysis()
    
    if not tv['available']:
        return True  # ถ้าไม่มี TV ก็ให้เทรดได้
    
    rec = tv['recommendation'].upper()
    
    if direction == "BUY":
        return rec in ['BUY', 'STRONG_BUY']
    elif direction == "SELL":
        return rec in ['SELL', 'STRONG_SELL']
    
    return False


# ==============================================================================
# SESSION & TIME
# ==============================================================================

def get_current_session() -> str:
    """ดู Session ปัจจุบัน"""
    utc_hour = datetime.now(timezone.utc).hour
    
    if config.london_start <= utc_hour < config.london_end and config.ny_start <= utc_hour < config.ny_end:
        return "OVERLAP"
    elif config.london_start <= utc_hour < config.london_end:
        return "LONDON"
    elif config.ny_start <= utc_hour < config.ny_end:
        return "NEW_YORK"
    elif config.asian_start <= utc_hour < config.asian_end:
        return "ASIAN"
    else:
        return "OFF"


def is_kill_zone() -> bool:
    """ตรวจสอบว่าอยู่ใน Kill Zone หรือไม่"""
    session = get_current_session()
    return session in ["LONDON", "NEW_YORK", "OVERLAP"]


# ==============================================================================
# ENTRY TYPE SYSTEM
# ==============================================================================

def determine_entry_type(direction: str, in_ob: bool, in_fvg: bool, in_ote: bool, 
                         liq_sweep: bool, trend_following: bool, ai_high_conf: bool,
                         sideway: bool, structure_break: bool, momentum: bool,
                         confluence: int, quality: int = 0, ai_confidence: float = 0.0,
                         ai_prediction_valid: bool = True) -> str:
    """
    ระบุประเภทการเข้า (Entry Type) ตามเงื่อนไขที่พบ
    
    Priority Order:
    1. STRUCTURE_BREAK - BOS/CHoCH signals
    3. ORDER_BLOCK - เข้าที่ Order Block
    4. FVG - เข้าที่ Fair Value Gap
    5. TREND_FOLLOWING - ตาม trend (EMA + OB)
    6. CONFLUENCE - Multiple zones overlap (3+)
    7. OTE - เข้าที่ Optimal Trade Entry zone
    8. LIQUIDITY_SWEEP - เข้าหลัง Liquidity Sweep
    9. MOMENTUM - Momentum + Volume spike
    10. SIDEWAY - Sideway strategy (S/R levels)
    """
    
    # ⚡ REMOVED: AI_HIGH_CONFIDENCE - ลบออกเพราะทำให้ขาดทุนทุกครั้ง
    
    # Priority 1: Structure Break
    if structure_break:
        return "STRUCTURE_BREAK"
    
    # Priority 3: Order Block
    if in_ob:
        return "ORDER_BLOCK"
    
    # Priority 4: Fair Value Gap
    if in_fvg:
        return "FVG"
    
    # Priority 5: Trend Following
    if trend_following:
        return "TREND_FOLLOWING"
    
    # Priority 6: Confluence (Multiple zones)
    if confluence >= 3:
        return "CONFLUENCE"
    
    # Priority 7: OTE
    if in_ote:
        return "OTE"
    
    # Priority 8: Liquidity Sweep
    if liq_sweep:
        return "LIQUIDITY_SWEEP"
    
    # Priority 9: Momentum
    if momentum:
        return "MOMENTUM"
    
    # Priority 10: Sideway
    if sideway:
        return "SIDEWAY"
    
    # Default fallback
    return "STANDARD"


def get_entry_type_priority(entry_type: str) -> int:
    """
    กำหนด Priority ของ Entry Type (1-5)
    1 = Highest priority, 5 = Lowest priority
    """
    priority_map = {
        # ⚡ REMOVED: "AI_HIGH_CONFIDENCE" - ลบออกเพราะทำให้ขาดทุนทุกครั้ง
        "STRUCTURE_BREAK": 1,
        "ORDER_BLOCK": 2,
        "FVG": 2,
        "TREND_FOLLOWING": 3,
        "CONFLUENCE": 3,
        "OTE": 4,
        "LIQUIDITY_SWEEP": 4,
        "MOMENTUM": 5,
        "SIDEWAY": 5,
        "STANDARD": 5
    }
    return priority_map.get(entry_type, 5)


def get_entry_type_description(entry_type: str) -> str:
    """อธิบาย Entry Type เป็นภาษาไทย"""
    descriptions = {
        # ⚡ REMOVED: "AI_HIGH_CONFIDENCE" - ลบออกเพราะทำให้ขาดทุนทุกครั้ง
        "STRUCTURE_BREAK": "Break of Structure / CHoCH",
        "ORDER_BLOCK": "Order Block Zone",
        "FVG": "Fair Value Gap",
        "TREND_FOLLOWING": "ตาม Trend (EMA + OB)",
        "CONFLUENCE": "หลาย Zone มาบรรจบ (3+)",
        "OTE": "Optimal Trade Entry Zone",
        "LIQUIDITY_SWEEP": "หลัง Liquidity Sweep",
        "MOMENTUM": "Momentum + Volume Spike",
        "SIDEWAY": "Sideway Strategy (S/R)",
        "STANDARD": "Standard Entry"
    }
    return descriptions.get(entry_type, "Unknown")


def is_valid_entry_type(entry_type: str) -> bool:
    """ตรวจสอบว่า entry_type เป็น valid entry type หรือไม่"""
    valid_types = {
        # ⚡ REMOVED: "AI_HIGH_CONFIDENCE" - ลบออกเพราะทำให้ขาดทุนทุกครั้ง
        "STRUCTURE_BREAK", "ORDER_BLOCK", "FVG",
        "TREND_FOLLOWING", "CONFLUENCE", "OTE", "LIQUIDITY_SWEEP",
        "MOMENTUM", "SIDEWAY", "STANDARD"
    }
    return entry_type in valid_types


def get_lot_multiplier(entry_type: str) -> float:
    """
    คำนวณ Lot Size Multiplier ตาม Entry Type
    Returns multiplier (e.g., 1.2 = +20%, 0.9 = -10%)
    """
    multipliers = {
        # ⚡ REMOVED: "AI_HIGH_CONFIDENCE" - ลบออกเพราะทำให้ขาดทุนทุกครั้ง
        "STRUCTURE_BREAK": 1.15,      # +15%
        "ORDER_BLOCK": 1.10,          # +10%
        "FVG": 1.05,                  # +5%
        "TREND_FOLLOWING": 1.10,      # +10%
        "CONFLUENCE": 1.15,           # +15%
        "OTE": 1.0,                   # No change
        "LIQUIDITY_SWEEP": 1.05,     # +5%
        "MOMENTUM": 1.05,             # ⚡ ลดจาก +15% เป็น +5% (priority ต่ำ)
        "SIDEWAY": 0.90,              # -10% (conservative)
        "STANDARD": 1.0                # No change
    }
    return multipliers.get(entry_type, 1.0)


def get_blocking_threshold(entry_type: str) -> float:
    """
    กำหนด ATR multiplier สำหรับ resistance/support blocking check ตาม entry type
    
    Returns:
        float: ATR multiplier (1.8 = เข้มงวด, 2.0 = ปานกลาง, 2.5 = ผ่อนปรน)
    """
    threshold_map = {
        "STRUCTURE_BREAK": 1.8,    # เข้มงวด - risky
        "ORDER_BLOCK": 1.8,        # เข้มงวด - priority สูง
        "FVG": 2.0,                # ปานกลาง - priority สูงแต่ FVG มักมี room
        "CONFLUENCE": 2.5,         # ผ่อนปรน - มีหลาย zones
        "TREND_FOLLOWING": 2.0,    # ปานกลาง
        "OTE": 2.0,                # ปานกลาง
        "LIQUIDITY_SWEEP": 2.0,    # ปานกลาง
        "MOMENTUM": 2.0,           # ปานกลาง
        "SIDEWAY": 2.5,            # ผ่อนปรน - อยู่ที่ S/R แล้ว
        "REVERSAL": 2.5,           # ผ่อนปรน - อยู่ที่ S/R แล้ว
        "STANDARD": 2.0            # ปานกลาง
    }
    return threshold_map.get(entry_type, 2.0)  # default 2.0


# ==============================================================================
# SIGNAL GENERATION - EASY MODE
# ==============================================================================

def calculate_quality_score(df, direction, structure, in_ob, in_fvg, in_ote, sweep, ai_direction, ai_confidence, in_demand=False, in_supply=False, near_support=False, near_resistance=False, bos_signal=False, choch_signal=False, tv_aligned=False):
    """
    🎯 IMPROVED Quality Score System with Weighted Scoring (Max 14 Points)
    
    Design Philosophy:
    - AI prediction is PRIMARY with weighted scoring based on confidence
    - Dynamic scoring adjusts based on market regime (trending vs ranging)
    - Confluence bonus for multiple factors aligning
    """
    return calculate_quality_score_improved(
        df, direction, structure, in_ob, in_fvg, in_ote, sweep,
        ai_direction, ai_confidence, in_demand, in_supply,
        near_support, near_resistance, bos_signal, choch_signal, tv_aligned
    )


def calculate_quality_score_improved(df, direction, structure, in_ob, in_fvg, in_ote, sweep, ai_direction, ai_confidence, in_demand=False, in_supply=False, near_support=False, near_resistance=False, bos_signal=False, choch_signal=False, tv_aligned=False):
    """
    🎯 IMPROVED Quality Score System with Weighted Scoring (Max 14 Points)
    
    Features:
    - Weighted scoring (AI confidence has higher weight)
    - Dynamic scoring based on market regime
    - Confluence bonus for multiple factors
    """
    score = 0.0  # Use float for weighted scoring
    reasons = []
    
    # Detect market regime for dynamic scoring
    market_regime = "RANGING"
    if structure in ["UPTREND", "DOWNTREND", "CHOCH_BULL", "CHOCH_BEAR"]:
        market_regime = "TRENDING"
    
    # Regime-based weight multipliers
    if market_regime == "TRENDING":
        # In trending markets, structure and zones are more important
        structure_weight = 1.2
        zone_weight = 1.1
        ai_weight = 1.0
    else:
        # In ranging markets, AI and confluence are more important
        structure_weight = 0.9
        zone_weight = 0.9
        ai_weight = 1.2
    
    # ===================================================================
    # 1. AI CONFIRMATION (Weighted, max 4 points) - MOST IMPORTANT
    # Weight increases with confidence level
    # ===================================================================
    ai_aligned = False
    if direction == "BUY" and ai_direction == "UP":
        ai_aligned = True
        if ai_confidence >= 0.90:
            score += 4.0 * ai_weight  # Ultra high confidence
            reasons.append("AI⭐⭐⭐⭐")
        elif ai_confidence >= 0.75:
            score += 3.0 * ai_weight  # High confidence
            reasons.append("AI⭐⭐⭐")
        elif ai_confidence >= 0.60:
            score += 2.0 * ai_weight  # Medium confidence
            reasons.append("AI⭐⭐")
        elif ai_confidence >= 0.50:
            score += 1.0 * ai_weight  # Low confidence
            reasons.append("AI⭐")
    elif direction == "SELL" and ai_direction == "DOWN":
        ai_aligned = True
        if ai_confidence >= 0.90:
            score += 4.0 * ai_weight
            reasons.append("AI⭐⭐⭐⭐")
        elif ai_confidence >= 0.75:
            score += 3.0 * ai_weight
            reasons.append("AI⭐⭐⭐")
        elif ai_confidence >= 0.60:
            score += 2.0 * ai_weight
            reasons.append("AI⭐⭐")
        elif ai_confidence >= 0.50:
            score += 1.0 * ai_weight
            reasons.append("AI⭐")
    
    # ===================================================================
    # 2. MARKET STRUCTURE (Weighted, max 2.5 points)
    # ===================================================================
    structure_aligned = False
    if direction == "BUY" and structure in ["UPTREND", "CHOCH_BULL"]:
        score += 2.5 * structure_weight
        structure_aligned = True
        reasons.append("Structure✓")
    elif direction == "SELL" and structure in ["DOWNTREND", "CHOCH_BEAR"]:
        score += 2.5 * structure_weight
        structure_aligned = True
        reasons.append("Structure✓")
    elif structure == "RANGING":
        # Ranging market gets partial credit if zones align
        if (direction == "BUY" and (in_ob or in_fvg or in_ote)) or \
           (direction == "SELL" and (in_ob or in_fvg or in_ote)):
            score += 1.0 * structure_weight
            reasons.append("Structure(Range)")
    
    # ===================================================================
    # 3. SMC ZONES (Weighted, 1 point each, max 3.5 points)
    # Confluence bonus: Multiple zones = extra points
    # ===================================================================
    zone_count = 0
    zone_score = 0.0
    
    if in_ob:
        zone_score += 1.0 * zone_weight
        zone_count += 1
        reasons.append("OB")
        
    if in_fvg:
        zone_score += 1.0 * zone_weight
        zone_count += 1
        reasons.append("FVG")
        
    if in_ote:
        zone_score += 1.0 * zone_weight
        zone_count += 1
        reasons.append("OTE")
    
    # Confluence bonus for multiple zones
    if zone_count >= 2:
        zone_score += 0.5  # Bonus for 2+ zones
        reasons.append("Zone+")
    
    score += zone_score
    
    # ===================================================================
    # 4. LIQUIDITY & SWEEPS (1 point) - Smart money footprints
    # ===================================================================
    if sweep:
        score += 1.0
        reasons.append("Sweep")
    
    # ===================================================================
    # 5. SUPPLY/DEMAND & S/R (1 point each, max 2 points)
    # ===================================================================
    if (direction == "BUY" and in_demand) or (direction == "SELL" and in_supply):
        score += 1.0
        reasons.append("S/D")
        
    if (direction == "BUY" and near_support) or (direction == "SELL" and near_resistance):
        score += 1.0
        reasons.append("S/R")
    
    # ===================================================================
    # 6. BOS/CHoCH SIGNALS (1.5 points) - Strong momentum confirmation
    # ===================================================================
    if bos_signal or choch_signal:
        score += 1.5
        reasons.append("BOS/CHoCH")
    
    # ===================================================================
    # 7. TRADINGVIEW ALIGNMENT (0.5 points) - External confirmation
    # ===================================================================
    if tv_aligned:
        score += 0.5
        reasons.append("TV✓")
    
    # ===================================================================
    # 8. CONFLUENCE BONUS (1-2 points) - Multiple factors aligning
    # ===================================================================
    confluence_score = 0
    if ai_aligned:
        confluence_score += 1
    if structure_aligned:
        confluence_score += 1
    if zone_count >= 2:
        confluence_score += 1
    if bos_signal or choch_signal:
        confluence_score += 1
    
    # Bonus increases with more factors
    if confluence_score >= 3:
        score += 2.0  # Strong confluence
        reasons.append("Confluence⭐⭐")
    elif confluence_score >= 2:
        score += 1.0  # Moderate confluence
        reasons.append("Confluence⭐")
    
    # Round to integer for final score
    final_score = int(round(score))
    
    # Cap at max score
    QUALITY_MAX_SCORE = 14
    return min(final_score, QUALITY_MAX_SCORE)


def generate_signals(df: pd.DataFrame, ai_direction: str = "NEUTRAL", ai_confidence: float = 0.0, 
                     quality_threshold: int = None, ai_threshold: float = None) -> Optional[dict]:
    """
    สร้างสัญญาณ Trading - AI + SMC + TradingView Integration
    
    IMPROVED: Uses EntrySignalEvaluator and AISMConfluence for better signal quality
    
    Args:
        df: DataFrame with OHLCV data and indicators
        ai_direction: AI prediction direction (UP/DOWN/NEUTRAL)
        ai_confidence: AI confidence level (0-1)
        quality_threshold: Override min quality score (for recovery mode)
        ai_threshold: Override AI confidence threshold (for recovery mode)
    """
    
    # ===== USE IMPROVED MODULES IF AVAILABLE =====
    if ENTRY_EVALUATOR_AVAILABLE and AI_SMC_INTEGRATION_AVAILABLE:
        try:
            # Use improved entry evaluator
            evaluator = EntrySignalEvaluator()
            ai_smc = AISMConfluence()
            
            # Calculate adaptive threshold
            recent_accuracy = None
            if hasattr(generate_signals, '_last_ai_accuracy'):
                recent_accuracy = generate_signals._last_ai_accuracy
            
            adaptive_threshold = calculate_adaptive_ai_threshold(
                df, 
                base_threshold=config.ai_confidence_threshold,
                recent_accuracy=recent_accuracy
            )
            
            # Apply AI-SMC integration
            confluence_result = ai_smc.calculate_confluence_score(df, ai_direction, ai_confidence)
            
            # Use weighted AI confidence
            weighted_ai_confidence = confluence_result.get('weighted_ai_confidence', ai_confidence)
            
            # Validate AI prediction
            is_valid, validation_reason = ai_smc.validate_ai_prediction(df, ai_direction, weighted_ai_confidence)
            if not is_valid and weighted_ai_confidence < 0.85:
                logger.debug(f"AI prediction not validated: {validation_reason}")
                # Still continue but with lower confidence
            
            # Apply zone filter
            zone_filter_passed = ai_smc.apply_zone_filter(df, ai_direction, weighted_ai_confidence)
            if not zone_filter_passed and weighted_ai_confidence < 0.80:
                logger.debug(f"AI prediction filtered by zone: {ai_direction} {weighted_ai_confidence:.2f}")
                return None
            
            # Use adaptive threshold
            ai_conf_threshold = adaptive_threshold if ai_threshold is None else ai_threshold
            min_quality = quality_threshold if quality_threshold is not None else config.min_quality_score
            
            # Evaluate entry using improved evaluator
            signal = evaluator.evaluate_entry(
                df, ai_direction, weighted_ai_confidence,
                quality_threshold=min_quality,
                ai_threshold=ai_conf_threshold
            )
            
            if signal:
                # Get structure for SL/TP calculation
                swing_high, swing_low = find_swing_points(df)
                if swing_high is None or swing_low is None:
                    return None
                structure = get_market_structure(df, swing_high, swing_low)
                
                # Add AI-SMC confluence data
                signal['ai_smc_confluence'] = confluence_result
                signal['weighted_ai_confidence'] = weighted_ai_confidence
                signal['validation_reason'] = validation_reason
                signal['structure'] = structure
                
                # Calculate dynamic SL/TP if position manager available
                if POSITION_MANAGER_AVAILABLE:
                    try:
                        market_regime = "TRENDING" if structure in ["UPTREND", "DOWNTREND", "BOS_UP", "BOS_DOWN"] else "RANGING"
                        sl, tp = calculate_dynamic_sl_tp(df, signal['direction'], signal['price'], market_regime)
                        signal['sl'] = sl
                        signal['tp'] = tp
                        logger.debug(f"✅ Dynamic SL/TP: SL={sl:.2f}, TP={tp:.2f} (Regime: {market_regime})")
                    except Exception as e:
                        logger.debug(f"Error calculating dynamic SL/TP: {e}, using legacy calculation")
                        # Will fall through to legacy calculation
                
                return signal
            
        except Exception as e:
            logger.warning(f"Error using improved modules, falling back to legacy: {e}")
            # Fall back to legacy implementation
    
    # ===== LEGACY IMPLEMENTATION (Fallback) =====
    # For recovery mode, lower thresholds can be passed
    min_quality = quality_threshold if quality_threshold is not None else config.min_quality_score
    ai_conf_threshold = ai_threshold if ai_threshold is not None else config.ai_confidence_threshold
    
    # Current values
    current_close = df['close'].iloc[-1]
    current_open = df['open'].iloc[-1] 
    current_atr = df['atr'].iloc[-1] if df['atr'].iloc[-1] > 0 else 1.0
    current_rsi = df['rsi'].iloc[-1]
    
    # ===== CALCULATE ATR Z-SCORE FOR VOLATILITY ADJUSTMENT =====
    atr_z = 0.0
    if 'atr' in df.columns and len(df) >= 50:
        atr_mean = df['atr'].rolling(50).mean().iloc[-1]
        atr_std = df['atr'].rolling(50).std().iloc[-1]
        if atr_std > 0:
            atr_z = (current_atr - atr_mean) / atr_std
    
    # ===== VOLATILITY MULTIPLIER FOR SL/TP =====
    # Higher volatility → wider SL/TP to avoid stop outs
    if atr_z > 2:
        volatility_multiplier = 2.0  # Very high volatility
    elif atr_z > 1.5:
        volatility_multiplier = 1.5  # High volatility
    elif atr_z > 1:
        volatility_multiplier = 1.2  # Moderate volatility
    else:
        volatility_multiplier = 1.0  # Normal volatility
    
    # ===== MTF TREND FILTER (H1) =====
    htf_trend = "NEUTRAL"
    htf_rsi = 50
    if config.use_mtf_filter:
        htf_data = get_htf_analysis(config.symbol)
        htf_trend = htf_data['trend']
        htf_rsi = htf_data['rsi']
        # logger.debug(f"HTF Check: {htf_trend} (RSI {htf_rsi:.1f})")
    
    # AI prediction is now passed in directly
    ai_votes = {} 
    
    # Swing Points & Structure
    
    # Swing Points & Structure
    swing_high, swing_low = find_swing_points(df)
    if swing_high is None or swing_low is None:
        return None
    
    structure = get_market_structure(df, swing_high, swing_low)
    pd_zone = get_premium_discount(df)
    
    # Order Blocks
    bull_obs, bear_obs = find_order_blocks(df)
    
    # FVG
    bull_fvgs, bear_fvgs = find_fvg(df)
    
    # Check if in zones
    in_bull_ob = any(ob['bottom'] <= current_close <= ob['top'] for ob in bull_obs)
    in_bear_ob = any(ob['bottom'] <= current_close <= ob['top'] for ob in bear_obs)
    in_bull_fvg = any(fvg['bottom'] <= current_close <= fvg['top'] for fvg in bull_fvgs)
    in_bear_fvg = any(fvg['bottom'] <= current_close <= fvg['top'] for fvg in bear_fvgs)
    in_buy_ote = is_in_buy_ote(current_close, df)
    in_sell_ote = is_in_sell_ote(current_close, df)
    
    # Liquidity Sweep
    buy_sweep, sell_sweep = detect_liquidity_sweep(df)
    
    # ===== NEW SMC ANALYSIS =====
    
    # Demand/Supply Zones
    in_demand, demand_zone = is_in_demand_zone(current_close, df)
    in_supply, supply_zone = is_in_supply_zone(current_close, df)
    
    # Support/Resistance
    sr_levels = get_sr_levels(df)
    near_support = (sr_levels['s1'] is not None) and abs(current_close - sr_levels['s1']) < current_atr
    near_resistance = (sr_levels['r1'] is not None) and abs(current_close - sr_levels['r1']) < current_atr
    
    # BOS/CHoCH
    bos = detect_bos(df)
    choch = detect_choch(df)
    bos_buy = bos['bos_up']
    bos_sell = bos['bos_down']
    choch_buy = choch['choch_bullish']
    choch_sell = choch['choch_bearish']
    
    # TradingView (optional)
    tv_buy_aligned = False
    tv_sell_aligned = False
    try:
        tv_buy_aligned = should_trade_with_tv("BUY")
        tv_sell_aligned = should_trade_with_tv("SELL")
    except:
        pass
    
    # Candle Confirmation (ผ่อนปรน)
    # Assuming candle_pattern is available from df or another function
    # For this example, let's assume df has 'candle_pattern' column or we can derive it.
    # If not, this part might need adjustment based on how candle patterns are detected.
    candle_pattern = df['candle_pattern'].iloc[-1] if 'candle_pattern' in df.columns else "NONE"

    # Filters (ผ่อนปรน)
    rsi_buy_ok = current_rsi < config.rsi_overbought
    rsi_sell_ok = current_rsi > config.rsi_oversold
    
    # ===== SIDEWAY TRADING STRATEGY =====
    # เมื่อตลาด Sideway ให้เทรดตามแนวรับ/แนวต้าน
    market_regime = detect_market_regime(df)
    sideway_buy = False
    sideway_sell = False
    
    if market_regime == "SIDEWAY":
        # Buy ที่แนวรับ (S1)
        if sr_levels['s1'] and near_support:
            # ต้องให้ AI ไม่ขัดแย้ง (ไม่ใช่ DOWN)
            if ai_direction != "DOWN":
                sideway_buy = True
                logger.debug(f"📊 Sideway Strategy: BUY at S1={sr_levels['s1']:.2f}")
        
        # Sell ที่แนวต้าน (R1)
        if sr_levels['r1'] and near_resistance:
            # ต้องให้ AI ไม่ขัดแย้ง (ไม่ใช่ UP)
            if ai_direction != "UP":
                sideway_sell = True
                logger.debug(f"📊 Sideway Strategy: SELL at R1={sr_levels['r1']:.2f}")
    
    # ===== MOMENTUM ENTRIES =====
    # เมื่อราคาเคลื่อนที่แรง (เกิน 1.5 ATR ใน 3 แท่ง)
    price_move_3bars = abs(df['close'].iloc[-1] - df['close'].iloc[-4])
    momentum_up = price_move_3bars > (current_atr * 1.5) and df['close'].iloc[-1] > df['close'].iloc[-4]
    momentum_down = price_move_3bars > (current_atr * 1.5) and df['close'].iloc[-1] < df['close'].iloc[-4]
    
    # ===== STRONG MOMENTUM FILTER (ลด quality threshold) =====
    # Strong momentum = price move > 2.0 ATR ใน 3 bars + AI confidence > 70%
    strong_momentum_up = price_move_3bars > (current_atr * 2.0) and df['close'].iloc[-1] > df['close'].iloc[-4]
    strong_momentum_down = price_move_3bars > (current_atr * 2.0) and df['close'].iloc[-1] < df['close'].iloc[-4]
    strong_momentum = (strong_momentum_up or strong_momentum_down) and ai_confidence > 0.70
    
    # ⚡ ลด quality threshold น้อยลงเพื่อเพิ่มความแม่นยำ (ไม่ให้ลดมากเกินไป)
    momentum_quality_adjustment = 0
    if strong_momentum:
        if price_move_3bars > (current_atr * 2.5):
            momentum_quality_adjustment = -1  # ⚡ ลดจาก -2 เป็น -1 (Very strong momentum)
        else:
            momentum_quality_adjustment = 0  # ⚡ ลดจาก -1 เป็น 0 (Strong momentum - ไม่ลด threshold)
        if momentum_quality_adjustment < 0:
            print(f"    🚀 Strong momentum detected: {price_move_3bars/current_atr:.2f} ATR, reducing quality threshold by {abs(momentum_quality_adjustment)}")
    
    # ===== AI ULTRA HIGH CONFIDENCE QUALITY ADJUSTMENT =====
    # ⚡ ลด quality threshold น้อยลงเพื่อเพิ่มความแม่นยำ (ไม่ให้ลดมากเกินไป)
    ai_quality_adjustment = 0
    if ai_confidence >= 0.95:
        ai_quality_adjustment = -1  # ⚡ ลดจาก -2 เป็น -1 (Ultra high confidence >= 95%)
    elif ai_confidence >= 0.90:
        ai_quality_adjustment = 0  # ⚡ ลดจาก -1 เป็น 0 (Very high confidence >= 90% - ไม่ลด threshold)
    
    # Apply both momentum and AI adjustments to quality threshold
    effective_min_quality = min_quality + momentum_quality_adjustment + ai_quality_adjustment
    effective_min_quality = max(7, effective_min_quality)  # ⚡ จำกัดไม่ให้ต่ำกว่า 7 (แทน 4) เพื่อเพิ่มความแม่นยำ
    
    if ai_quality_adjustment < 0:
        print(f"    🤖 AI Ultra High Confidence ({ai_confidence*100:.0f}%), reducing quality threshold by {abs(ai_quality_adjustment)}")
    
    # ===== VOLUME SPIKE =====
    vol_avg = df['tick_volume'].rolling(20).mean().iloc[-1]
    vol_spike = df['tick_volume'].iloc[-1] > (vol_avg * 1.5)
    
    # ===== TREND FOLLOWING MODE =====
    # เมื่อมี Bear OB และ EMA ลง → ตาม trend ได้
    ema_downtrend = df['ema_8'].iloc[-1] < df['ema_21'].iloc[-1]
    ema_uptrend = df['ema_8'].iloc[-1] > df['ema_21'].iloc[-1]
    
    # Trend sell: มี Bear OB + EMA ลง + AI ไม่ใช่ UP
    trend_sell = len(bear_obs) > 0 and ema_downtrend and ai_direction != "UP"
    # Trend buy: มี Bull OB + EMA ขึ้น + AI ไม่ใช่ DOWN
    trend_buy = len(bull_obs) > 0 and ema_uptrend and ai_direction != "DOWN"
    
    # ===== PRICE MOVEMENT VALIDATION (เข้มงวดขึ้น) =====
    # ตรวจสอบ price movement จริงๆ ก่อนใช้ AI prediction
    # ดู price movement ใน 5-10 แท่งล่าสุด (เพิ่ม lookback)
    lookback_bars = min(10, len(df))
    price_movement_up = False
    price_movement_down = False
    strong_price_movement_down = False
    strong_price_movement_up = False
    
    if lookback_bars >= 5:
        # ตรวจสอบ price movement จาก 5-10 แท่งล่าสุด
        recent_closes = df['close'].iloc[-lookback_bars:].values
        price_change = recent_closes[-1] - recent_closes[0]
        price_change_pct = (price_change / recent_closes[0]) * 100
        
        # ⚡ ลด threshold เป็น 0.05% (เข้มงวดขึ้น) เพื่อตรวจจับ downtrend ที่ช้า
        # ถ้า price ขึ้นมากกว่า 0.05% ใน 5-10 แท่ง → price movement UP
        if price_change_pct > 0.05:
            price_movement_up = True
            # ถ้าขึ้นมากกว่า 0.2% → strong movement
            if price_change_pct > 0.2:
                strong_price_movement_up = True
        # ถ้า price ลงมากกว่า 0.05% ใน 5-10 แท่ง → price movement DOWN
        elif price_change_pct < -0.05:
            price_movement_down = True
            # ถ้าลงมากกว่า 0.2% → strong movement
            if price_change_pct < -0.2:
                strong_price_movement_down = True
    
    # ตรวจสอบ EMA trend
    ema_trend_up = ema_uptrend
    ema_trend_down = ema_downtrend
    
    # ตรวจสอบ Structure trend (เข้มงวดขึ้น)
    # ⚡ เพิ่ม "BULLISH" และ "BEARISH" จาก get_market_structure()
    structure_uptrend = structure in ["UPTREND", "CHOCH_BULL", "BOS_UP", "BULLISH"]
    structure_downtrend = structure in ["DOWNTREND", "CHOCH_BEAR", "BOS_DOWN", "BEARISH"]
    
    # ===== AI PREDICTION VALIDATION (เข้มงวดขึ้นมาก) =====
    # ตรวจสอบว่า AI prediction ตรงกับ price movement, EMA trend, และ Structure trend หรือไม่
    ai_prediction_valid_buy = False
    ai_prediction_valid_sell = False
    
    if ai_direction == "UP":
        # ⚡ AI บอก UP → ต้องมีอย่างน้อย 1 ใน 3: price movement UP, EMA trend UP, หรือ Structure UPTREND
        has_bullish_confirmation = price_movement_up or ema_trend_up or structure_uptrend
        
        # ⚡ เพิ่มความเข้มงวด: ถ้า structure เป็น DOWNTREND → ไม่ยอมรับ AI prediction (ขัดแย้งกับ structure)
        if structure_downtrend:
            ai_prediction_valid_buy = False
            if ai_confidence >= 0.80:
                logger.warning(f"⚠️ AI prediction UP {ai_confidence*100:.1f}% แต่ structure เป็น DOWNTREND → ไม่ยอมรับ AI prediction")
                ai_confidence = ai_confidence * 0.6  # ⚡ ลด confidence 40% (เพิ่มจาก 50%)
        elif has_bullish_confirmation:
            ai_prediction_valid_buy = True
        # ⚡ ถ้า price movement DOWN และ (EMA trend DOWN หรือ Structure DOWNTREND) → AI prediction ไม่ valid
        elif price_movement_down and (ema_trend_down or structure_downtrend):
            ai_prediction_valid_buy = False
            # ⚡ ลด confidence มากถ้า AI prediction ขัดแย้งกับ market
            if ai_confidence >= 0.80:
                logger.warning(f"⚠️ AI prediction UP {ai_confidence*100:.1f}% แต่ market ลงชัดเจน (Price:{price_change_pct:.2f}%, EMA:{'DOWN' if ema_trend_down else 'UP'}, Structure:{structure}) → ลด confidence มาก")
                ai_confidence = ai_confidence * 0.5  # ⚡ ลด confidence 50% (เพิ่มจาก 30%)
        # ⚡ ถ้า strong price movement DOWN → invalid ทันที
        elif strong_price_movement_down:
            ai_prediction_valid_buy = False
            if ai_confidence >= 0.80:
                logger.warning(f"⚠️ AI prediction UP {ai_confidence*100:.1f}% แต่ strong price movement DOWN ({price_change_pct:.2f}%) → invalid")
                ai_confidence = ai_confidence * 0.4  # ⚡ ลด confidence 60%
        else:
            # ⚡ ไม่มี clear trend → ไม่ควรยอมรับ AI prediction โดยอัตโนมัติ แต่ลด confidence ลง
            ai_prediction_valid_buy = True  # ยังยอมรับได้ แต่ลด confidence
            if ai_confidence >= 0.80:
                ai_confidence = ai_confidence * 0.85  # ⚡ ลด confidence 15% เมื่อไม่มี clear confirmation
    
    if ai_direction == "DOWN":
        # ⚡ AI บอก DOWN → ต้องมีอย่างน้อย 1 ใน 3: price movement DOWN, EMA trend DOWN, หรือ Structure DOWNTREND
        has_bearish_confirmation = price_movement_down or ema_trend_down or structure_downtrend
        
        # ⚡ เพิ่มความเข้มงวด: ถ้า structure เป็น UPTREND → ไม่ยอมรับ AI prediction (ขัดแย้งกับ structure)
        if structure_uptrend:
            ai_prediction_valid_sell = False
            if ai_confidence >= 0.80:
                logger.warning(f"⚠️ AI prediction DOWN {ai_confidence*100:.1f}% แต่ structure เป็น UPTREND → ไม่ยอมรับ AI prediction")
                ai_confidence = ai_confidence * 0.6  # ⚡ ลด confidence 40% (เพิ่มจาก 50%)
        elif has_bearish_confirmation:
            ai_prediction_valid_sell = True
        # ⚡ ถ้า price movement UP และ (EMA trend UP หรือ Structure UPTREND) → AI prediction ไม่ valid
        elif price_movement_up and (ema_trend_up or structure_uptrend):
            ai_prediction_valid_sell = False
            # ⚡ ลด confidence มากถ้า AI prediction ขัดแย้งกับ market
            if ai_confidence >= 0.80:
                logger.warning(f"⚠️ AI prediction DOWN {ai_confidence*100:.1f}% แต่ market ขึ้นชัดเจน (Price:{price_change_pct:.2f}%, EMA:{'UP' if ema_trend_up else 'DOWN'}, Structure:{structure}) → ลด confidence มาก")
                ai_confidence = ai_confidence * 0.5  # ⚡ ลด confidence 50% (เพิ่มจาก 30%)
        # ⚡ ถ้า strong price movement UP → invalid ทันที
        elif strong_price_movement_up:
            ai_prediction_valid_sell = False
            if ai_confidence >= 0.80:
                logger.warning(f"⚠️ AI prediction DOWN {ai_confidence*100:.1f}% แต่ strong price movement UP ({price_change_pct:.2f}%) → invalid")
                ai_confidence = ai_confidence * 0.4  # ⚡ ลด confidence 60%
        else:
            # ⚡ ไม่มี clear trend → ไม่ควรยอมรับ AI prediction โดยอัตโนมัติ แต่ลด confidence ลง
            ai_prediction_valid_sell = True  # ยังยอมรับได้ แต่ลด confidence
            if ai_confidence >= 0.80:
                ai_confidence = ai_confidence * 0.85  # ⚡ ลด confidence 15% เมื่อไม่มี clear confirmation
    
    # ⚡ REMOVED: AI HIGH CONFIDENCE OVERRIDE - ลบออกเพราะทำให้ขาดทุนทุกครั้ง
    # ai_high_conf_buy = ai_direction == "UP" and ai_confidence >= 0.80 and ai_prediction_valid_buy
    # ai_high_conf_sell = ai_direction == "DOWN" and ai_confidence >= 0.80 and ai_prediction_valid_sell
    # ai_ultra_high_conf_buy = ai_direction == "UP" and ai_confidence >= 0.90 and ai_prediction_valid_buy
    # ai_ultra_high_conf_sell = ai_direction == "DOWN" and ai_confidence >= 0.90 and ai_prediction_valid_sell
    
    # ===== KILL ZONE BOOST =====
    # ในช่วง Kill Zone ให้เข้าง่ายขึ้น
    in_killzone = is_kill_zone()
    
    # ===== CANDLE CONFIRMATION (STRICT COLOR CHECK) =====
    # Mutual Exclusive: A candle cannot be both Bullish and Bearish for confirmation
    is_green_candle = current_close > current_open
    is_red_candle = current_close < current_open
    
    # Bullish pattern: Green Candle + (Hammer OR Engulfing OR Momentum)
    bull_pattern = is_green_candle and (candle_pattern == "Hammer" or candle_pattern == "Bullish Engulfing" or momentum_up)
    
    # Bearish pattern: Red Candle + (Shooting Star OR Engulfing OR Momentum)
    bear_pattern = is_red_candle and (candle_pattern == "Shooting Star" or candle_pattern == "Bearish Engulfing" or momentum_down)

    # Weak confirmation (Just color + Zone)
    weak_bull_confirm = is_green_candle and (in_bull_ob or in_bull_fvg or near_support)
    weak_bear_confirm = is_red_candle and (in_bear_ob or in_bear_fvg or near_resistance)
    
    bull_confirm = bull_pattern
    bear_confirm = bear_pattern
    
    # ===== BUY CONDITIONS =====
    buy_zone = in_bull_ob or in_bull_fvg or in_buy_ote or buy_sweep or pd_zone == "DISCOUNT" or in_demand or near_support or sideway_buy or (momentum_up and vol_spike) or trend_buy
    # ⚡ ไม่ใช้ AI prediction เป็นสัญญาณเข้า - ดูจาก structure, zones, และ indicators อื่นๆ แทน
    ai_buy = False  # ai_direction == "UP" and ai_confidence >= ai_conf_threshold  # REMOVED: ไม่ใช้ AI prediction
    structure_buy = bos_buy or choch_buy
    
    # ใช้ weak confirmation ถ้ามี kill zone หรือ AI สูง
    # ถ้า AI confidence >= 90% ให้ข้าม candle confirmation ได้เลย
    final_bull_confirm = bull_confirm or weak_bull_confirm  # ⚡ REMOVED: ai_high_conf_buy และ ai_ultra_high_conf_buy
    
    if final_bull_confirm and (buy_zone or structure_buy) and rsi_buy_ok:  # ⚡ REMOVED: ai_buy - ไม่ใช้ AI prediction เป็นสัญญาณเข้า
        quality = calculate_quality_score(
            df, "BUY", structure,
            in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep,
            ai_direction, ai_confidence,
            in_demand=in_demand,
            in_supply=False,
            near_support=near_support,
            near_resistance=False,
            bos_signal=bos_buy,
            choch_signal=choch_buy,
            tv_aligned=tv_buy_aligned
        )
        
        if quality >= effective_min_quality:  # Uses momentum-adjusted threshold
            
            # ===== STRUCTURE ALIGNMENT REQUIREMENT =====
            # ⚡ BUY: ต้องมี structure เป็น UPTREND/CHOCH_BULL/BULLISH หรือ RANGING (ไม่ใช่ DOWNTREND/BEARISH)
            # เพื่อเพิ่มความแม่นยำ - ไม่เทรดขัด trend
            structure_aligned_buy = structure in ["UPTREND", "CHOCH_BULL", "RANGING", "BOS_UP", "BULLISH"]
            if not structure_aligned_buy:
                logger.debug(f"⚠️ BUY signal filtered: Structure {structure} ไม่สอดคล้องกับ BUY (ต้องเป็น UPTREND/CHOCH_BULL/BULLISH/RANGING)")
                return None
            
            # ===== ULTIMATE FILTER: MTF TREND CHECK =====
            # Ignore BUY signal if H1 Trend is DOWN, unless it's a high-quality Reversal (Score >= 9)
            if config.use_mtf_filter and "DOWN" in htf_trend and quality < 9:
                 return None

            # --- SCALPING OPTIMIZED TP/SL (BUY) ---
            # 1. SL Logic: Priority to Swing Low (with volatility adjustment)
            # swing_low already defined from find_swing_points(df) earlier
            
            base_sl_atr = 0.8  # Base SL multiplier
            base_tp_atr = 1.5  # Base TP multiplier (for R:R)
            
            # Apply volatility multiplier to base ATR distances
            sl_atr_mult = base_sl_atr * volatility_multiplier
            tp_atr_mult = base_tp_atr * volatility_multiplier
            
            if swing_low and swing_low < current_close:
                sl_dist = current_close - swing_low
                # Clamp SL if too wide (Trend) or too tight (Noise)
                max_sl_dist = current_atr * (1.5 * volatility_multiplier)
                min_sl_dist = current_atr * (0.5 * volatility_multiplier)
                if sl_dist > max_sl_dist:
                    sl = current_close - (current_atr * (1.0 * volatility_multiplier)) # Cap
                elif sl_dist < min_sl_dist:
                    sl = current_close - (current_atr * sl_atr_mult) # Min with volatility
                else:
                    sl = swing_low - (current_atr * 0.1) # Slightly below swing
            else:
                sl = current_close - (current_atr * sl_atr_mult) # Default with volatility
            
            # 2. TP Logic: Risk:Reward 1:1.5 Minimum (adjusted for volatility)
            risk_dist = current_close - sl
            min_reward_dist = risk_dist * tp_atr_mult  # Wider TP in volatile markets
            tp = current_close + min_reward_dist
            
            # 3. S/R Check (Resistance)
            if sr_levels['r1'] and sr_levels['r1'] > current_close:
                dist_to_r1 = sr_levels['r1'] - current_close
                if dist_to_r1 >= min_reward_dist:
                    # If R1 provides better than 1:1.5, aim for R1
                    tp = sr_levels['r1'] - (current_atr * 0.1)
                # If R1 is too close (e.g. 1:1), stick to calculated TP (breakout expectation)
            
            lot_size = config.lot_size
            ai_reasoning = f"Scalping Mode: RR 1:1.5 (Risk: {risk_dist:.2f}, Reward: {tp-current_close:.2f})"
            
            # Calculate confluence score (ไม่นับ ai_buy เพราะไม่ใช้ AI prediction เป็นสัญญาณเข้า)
            confluence = sum([in_bull_ob, in_bull_fvg, in_buy_ote, buy_sweep, 
                            structure_buy, in_demand, near_support, tv_buy_aligned])
            
            # ===== CONFLUENCE REQUIREMENT =====
            # ⚡ สำหรับ quality score >= 8 ต้องมี confluence >= 2 (อย่างน้อย 2 factors มาบรรจบ)
            # เพื่อเพิ่มความแม่นยำ - ไม่เทรดถ้าไม่มี multiple confirmations
            if quality >= 8 and confluence < 2:
                logger.debug(f"⚠️ BUY signal filtered: Quality {quality} แต่ confluence {confluence} < 2 (ต้องมีอย่างน้อย 2 factors)")
                return None
            
            stars = min(5, max(1, quality // 2))
            
            # Determine entry type
            entry_type = determine_entry_type(
                direction="BUY",
                in_ob=in_bull_ob,
                in_fvg=in_bull_fvg,
                in_ote=in_buy_ote,
                liq_sweep=buy_sweep,
                trend_following=trend_buy,
                ai_high_conf=False,  # ⚡ REMOVED: ai_high_conf_buy - ลบออกเพราะทำให้ขาดทุนทุกครั้ง
                sideway=sideway_buy,
                structure_break=structure_buy,
                momentum=(momentum_up and vol_spike),
                confluence=confluence,
                quality=quality,
                ai_confidence=ai_confidence,
                ai_prediction_valid=ai_prediction_valid_buy
            )
            
            # ===== ENTRY TYPE PRIORITY FILTER =====
            # ⚡ Entry types ที่มี priority ต่ำ (4-5) ต้องมี quality score >= 10
            # Entry types ที่มี priority สูง (1-2) ใช้ quality score >= 9 ได้
            # เพื่อเพิ่มความแม่นยำ - entry types ที่ไม่ดีต้องมี quality สูงกว่า
            entry_priority = get_entry_type_priority(entry_type)
            if entry_priority >= 4 and quality < 10:
                logger.debug(f"⚠️ BUY signal filtered: Entry type {entry_type} (Priority {entry_priority}) ต้องมี quality >= 10 แต่ได้ {quality}")
                return None
            
            # ===== RESISTANCE BLOCKING CHECK =====
            # ⚡ ตรวจสอบว่าอยู่ใกล้หรือติดกับ resistance zone หรือไม่
            # ใช้ threshold ที่เหมาะสมตาม entry type
            blocking_threshold = get_blocking_threshold(entry_type)
            is_blocked, block_reason = check_resistance_blocking(df, current_close, "BUY", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"🚫 BUY signal ({entry_type}) REJECTED: {block_reason}")
                return None
            
            return {
                'direction': 'BUY',
                'price': current_close,
                'sl': sl,
                'tp': tp,
                'lot_size': lot_size,
                'quality': quality,
                'structure': structure,
                'zone': pd_zone,
                'session': get_current_session(),
                'ai_direction': ai_direction,
                'ai_confidence': ai_confidence,
                'in_ob': in_bull_ob,
                'in_fvg': in_bull_fvg,
                'in_ote': in_buy_ote,
                'liq_sweep': buy_sweep,
                'in_demand': in_demand,
                'near_support': near_support,
                'bos': bos_buy,
                'choch': choch_buy,
                'tv_aligned': tv_buy_aligned,
                'stars': stars,
                'confluence': confluence,
                'ai_reasoning': ai_reasoning,
                'sr_levels': sr_levels,
                'entry_type': entry_type,
                'entry_type_priority': get_entry_type_priority(entry_type),
                'entry_type_description': get_entry_type_description(entry_type)
            }
    
    # ===== TREND FOLLOWING MODE =====
    # เมื่อมี Bear OB และ EMA ลง → ตาม trend ได้
    ema_downtrend = df['ema_8'].iloc[-1] < df['ema_21'].iloc[-1]
    ema_uptrend = df['ema_8'].iloc[-1] > df['ema_21'].iloc[-1]
    
    # Trend sell: มี Bear OB + EMA ลง + AI ไม่ใช่ UP
    trend_sell = len(bear_obs) > 0 and ema_downtrend and ai_direction != "UP"
    # Trend buy: มี Bull OB + EMA ขึ้น + AI ไม่ใช่ DOWN
    trend_buy = len(bull_obs) > 0 and ema_uptrend and ai_direction != "DOWN"
    
    
    # ===== SELL CONDITIONS =====
    sell_zone = in_bear_ob or in_bear_fvg or in_sell_ote or sell_sweep or pd_zone == "PREMIUM" or in_supply or near_resistance or sideway_sell or trend_sell or (momentum_down and vol_spike)
    # ⚡ ไม่ใช้ AI prediction เป็นสัญญาณเข้า - ดูจาก structure, zones, และ indicators อื่นๆ แทน
    ai_sell = False  # ai_direction == "DOWN" and ai_confidence >= ai_conf_threshold  # REMOVED: ไม่ใช้ AI prediction
    structure_sell = bos_sell or choch_sell
    
    # ผ่อนปรน RSI สำหรับ trend following และ momentum
    rsi_sell_ok_trend = current_rsi > 20  # ผ่อนปรนจาก 25 เป็น 20 สำหรับ trend
    
    # ใช้ weak confirmation ถ้ามี kill zone หรือ AI สูง
    # ถ้า AI confidence >= 90% ให้ข้าม candle confirmation ได้เลย
    final_bear_confirm = bear_confirm or weak_bear_confirm  # ⚡ REMOVED: ai_high_conf_sell และ ai_ultra_high_conf_sell
    
    if final_bear_confirm and (sell_zone or structure_sell) and (rsi_sell_ok or (trend_sell and rsi_sell_ok_trend) or (momentum_down and rsi_sell_ok_trend)):  # ⚡ REMOVED: ai_sell - ไม่ใช้ AI prediction เป็นสัญญาณเข้า
        quality = calculate_quality_score(
            df, "SELL", structure,
            in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
            ai_direction, ai_confidence,
            in_demand=False,
            in_supply=in_supply,
            near_support=False,
            near_resistance=near_resistance,
            bos_signal=bos_sell,
            choch_signal=choch_sell,
            tv_aligned=tv_sell_aligned
        )
        
        if quality >= effective_min_quality:  # Uses momentum-adjusted threshold
            
            # ===== STRUCTURE ALIGNMENT REQUIREMENT =====
            # ⚡ SELL: ต้องมี structure เป็น DOWNTREND/CHOCH_BEAR/BEARISH หรือ RANGING (ไม่ใช่ UPTREND/BULLISH)
            # เพื่อเพิ่มความแม่นยำ - ไม่เทรดขัด trend
            structure_aligned_sell = structure in ["DOWNTREND", "CHOCH_BEAR", "RANGING", "BOS_DOWN", "BEARISH"]
            if not structure_aligned_sell:
                logger.debug(f"⚠️ SELL signal filtered: Structure {structure} ไม่สอดคล้องกับ SELL (ต้องเป็น DOWNTREND/CHOCH_BEAR/BEARISH/RANGING)")
                return None
            
            # ===== ULTIMATE FILTER: MTF TREND CHECK =====
            # Ignore SELL signal if H1 Trend is UP, unless it's a high-quality Reversal (Score >= 9)
            if config.use_mtf_filter and "UP" in htf_trend and quality < 9:
                 return None

            # --- SCALPING OPTIMIZED TP/SL (SELL) ---
            # 1. SL Logic: Priority to Swing High (with volatility adjustment)
            # swing_high already defined from find_swing_points(df) earlier
            
            base_sl_atr = 0.8  # Base SL multiplier
            base_tp_atr = 1.5  # Base TP multiplier (for R:R)
            
            # Apply volatility multiplier to base ATR distances
            sl_atr_mult = base_sl_atr * volatility_multiplier
            tp_atr_mult = base_tp_atr * volatility_multiplier
            
            if swing_high and swing_high > current_close:
                sl_dist = swing_high - current_close
                # Clamp SL
                max_sl_dist = current_atr * (1.5 * volatility_multiplier)
                min_sl_dist = current_atr * (0.5 * volatility_multiplier)
                if sl_dist > max_sl_dist:
                    sl = current_close + (current_atr * (1.0 * volatility_multiplier)) # Cap
                elif sl_dist < min_sl_dist:
                    sl = current_close + (current_atr * sl_atr_mult) # Min with volatility
                else:
                    sl = swing_high + (current_atr * 0.1) # Slightly above swing
            else:
                sl = current_close + (current_atr * sl_atr_mult) # Default with volatility
            
            # 2. TP Logic: Risk:Reward 1:1.5 Minimum (adjusted for volatility)
            risk_dist = sl - current_close
            min_reward_dist = risk_dist * tp_atr_mult  # Wider TP in volatile markets
            tp = current_close - min_reward_dist
            
            # 3. S/R Check (Support)
            if sr_levels['s1'] and sr_levels['s1'] < current_close:
                dist_to_s1 = current_close - sr_levels['s1']
                if dist_to_s1 >= min_reward_dist:
                    # If S1 provides better than 1:1.5, aim for S1
                    tp = sr_levels['s1'] + (current_atr * 0.1)
                # If S1 is too close, stick to calculated TP (breakout expectation)
                
            lot_size = config.lot_size
            ai_reasoning = f"Scalping Mode: RR 1:1.5 (Risk: {risk_dist:.2f}, Reward: {current_close-tp:.2f})"
            
            # Calculate confluence score (ไม่นับ ai_sell เพราะไม่ใช้ AI prediction เป็นสัญญาณเข้า)
            confluence = sum([in_bear_ob, in_bear_fvg, in_sell_ote, sell_sweep,
                            structure_sell, in_supply, near_resistance, tv_sell_aligned])
            
            # ===== CONFLUENCE REQUIREMENT =====
            # ⚡ สำหรับ quality score >= 8 ต้องมี confluence >= 2 (อย่างน้อย 2 factors มาบรรจบ)
            # เพื่อเพิ่มความแม่นยำ - ไม่เทรดถ้าไม่มี multiple confirmations
            if quality >= 8 and confluence < 2:
                logger.debug(f"⚠️ SELL signal filtered: Quality {quality} แต่ confluence {confluence} < 2 (ต้องมีอย่างน้อย 2 factors)")
                return None
            
            stars = min(5, max(1, quality // 2))
            
            # Determine entry type
            entry_type = determine_entry_type(
                direction="SELL",
                in_ob=in_bear_ob,
                in_fvg=in_bear_fvg,
                in_ote=in_sell_ote,
                liq_sweep=sell_sweep,
                trend_following=trend_sell,
                ai_high_conf=False,  # ⚡ REMOVED: ai_high_conf_sell - ลบออกเพราะทำให้ขาดทุนทุกครั้ง
                sideway=sideway_sell,
                structure_break=structure_sell,
                momentum=(momentum_down and vol_spike),
                confluence=confluence,
                quality=quality,
                ai_confidence=ai_confidence,
                ai_prediction_valid=ai_prediction_valid_sell
            )
            
            # ===== ENTRY TYPE PRIORITY FILTER =====
            # ⚡ Entry types ที่มี priority ต่ำ (4-5) ต้องมี quality score >= 10
            # Entry types ที่มี priority สูง (1-2) ใช้ quality score >= 9 ได้
            # เพื่อเพิ่มความแม่นยำ - entry types ที่ไม่ดีต้องมี quality สูงกว่า
            entry_priority = get_entry_type_priority(entry_type)
            if entry_priority >= 4 and quality < 10:
                logger.debug(f"⚠️ SELL signal filtered: Entry type {entry_type} (Priority {entry_priority}) ต้องมี quality >= 10 แต่ได้ {quality}")
                return None
            
            # ===== SUPPORT BLOCKING CHECK =====
            # ⚡ ตรวจสอบว่าอยู่ใกล้หรือติดกับ support zone หรือไม่
            # ใช้ threshold ที่เหมาะสมตาม entry type
            blocking_threshold = get_blocking_threshold(entry_type)
            is_blocked, block_reason = check_resistance_blocking(df, current_close, "SELL", atr_multiplier=blocking_threshold)
            if is_blocked:
                logger.debug(f"🚫 SELL signal ({entry_type}) REJECTED: {block_reason}")
                return None
            
            return {
                'direction': 'SELL',
                'price': current_close,
                'sl': sl,
                'tp': tp,
                'lot_size': lot_size,
                'quality': quality,
                'structure': structure,
                'zone': pd_zone,
                'session': get_current_session(),
                'ai_direction': ai_direction,
                'ai_confidence': ai_confidence,
                'in_ob': in_bear_ob,
                'in_fvg': in_bear_fvg,
                'in_ote': in_sell_ote,
                'liq_sweep': sell_sweep,
                'in_supply': in_supply,
                'near_resistance': near_resistance,
                'bos': bos_sell,
                'choch': choch_sell,
                'tv_aligned': tv_sell_aligned,
                'stars': stars,
                'confluence': confluence,
                'ai_reasoning': ai_reasoning,
                'sr_levels': sr_levels,
                'entry_type': entry_type,
                'entry_type_priority': get_entry_type_priority(entry_type),
                'entry_type_description': get_entry_type_description(entry_type)
            }
    
    # ===== DEBUG: แสดงเหตุผลที่ไม่มี Signal =====
    # logger.info(f"🔍 DEBUG - No Signal Generated")
    # logger.info(f"   BUY: zone={buy_zone} ai={ai_buy} struct={structure_buy} candle={final_bull_confirm} rsi={rsi_buy_ok}")
    # logger.info(f"   SELL: zone={sell_zone} ai={ai_sell} struct={structure_sell} candle={final_bear_confirm} rsi={rsi_sell_ok}")
    # logger.info(f"   SELL DETAILS: Zone({in_bear_ob}|{pd_zone}|{trend_sell}|{sideway_sell}) Confirm({bear_confirm}|{weak_bear_confirm})")
    
    return None


# ==============================================================================
# TRADING EXECUTION
# ==============================================================================

def get_open_positions(symbol: str) -> list:
    """ดึงรายการ Positions ที่เปิดอยู่"""
    positions = mt5.positions_get(symbol=symbol)
    return list(positions) if positions else []


def open_trade(signal: dict) -> bool:
    """เปิด Trade พร้อม SL/TP และ Risk Management"""
    global trade_logger
    symbol = config.symbol
    
    # ===== SAFETY CHECKS =====
    can_trade_now, reason = can_trade()
    if not can_trade_now:
        logger.warning(reason)
        return False
    
    positions = get_open_positions(symbol)
    if len(positions) >= config.max_trades:
        logger.warning(f"⚠️ Max trades reached ({config.max_trades})")
        return False
    
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        logger.error(f"Symbol {symbol} not found")
        return False
    
    if not symbol_info.visible:
        if not mt5.symbol_select(symbol, True):
            logger.error(f"Failed to select {symbol}")
            return False
    
    price = mt5.symbol_info_tick(symbol).ask if signal['direction'] == 'BUY' else mt5.symbol_info_tick(symbol).bid

    # Enforce minimum risk:reward at execution time (skip if disabled)
    if config.min_risk_reward > 0:
        rr_denominator = abs(price - signal['sl'])
        if rr_denominator == 0:
            logger.warning("⚠️ Invalid SL (zero distance)")
            return False
        rr = abs(signal['tp'] - price) / rr_denominator
        if rr < config.min_risk_reward:
            logger.warning(f"⚠️ Skipping trade, R:R {rr:.2f} below min {config.min_risk_reward}")
            return False
    
    # ===== CALCULATE DYNAMIC LOT SIZE =====
    sl_distance = abs(price - signal['sl'])
    sl_pips = sl_distance / symbol_info.point
    
    # Calculate ADX and ATR z-score for trend/volatility adjustment
    adx_value = None
    atr_z_value = None
    if 'sr_levels' in signal and signal.get('sr_levels'):
        # Try to get from signal dict if available
        # Otherwise calculate from current market data
        try:
            # Get recent candles for calculation
            df_recent = get_candles(symbol, config.timeframe, 100)
            if df_recent is not None and len(df_recent) >= 50:
                df_recent = calculate_indicators(df_recent)
                # Calculate ADX
                adx_series = ta.trend.adx(df_recent['high'], df_recent['low'], df_recent['close'], window=14)
                adx_value = adx_series.iloc[-1] if len(adx_series) > 0 else None
                
                # Calculate ATR z-score
                if 'atr' in df_recent.columns:
                    atr_mean = df_recent['atr'].rolling(50).mean().iloc[-1]
                    atr_std = df_recent['atr'].rolling(50).std().iloc[-1]
                    current_atr = df_recent['atr'].iloc[-1]
                    if atr_std > 0:
                        atr_z_value = (current_atr - atr_mean) / atr_std
        except Exception as e:
            logger.debug(f"Could not calculate ADX/ATR_z: {e}")
    
    # Check if AI calculated lot size
    if 'lot_size' in signal and signal['lot_size'] > 0:
        lot_size = signal['lot_size']
        ai_reasoning = signal.get('ai_reasoning', 'AI calculated')
        logger.info(f"🧠 AI Lot: {lot_size} | {ai_reasoning}")
    elif config.use_dynamic_lot:
        lot_size = calculate_dynamic_lot_size(sl_pips, adx=adx_value, atr_z=atr_z_value)
        trend_info = ""
        if adx_value is not None and atr_z_value is not None:
            trend_info = f" (ADX: {adx_value:.1f}, ATR_z: {atr_z_value:.2f})"
        logger.info(f"📊 Dynamic Lot: {lot_size} (Risk: {config.risk_per_trade_percent}%){trend_info}")
    else:
        lot_size = config.lot_size
    
    # ===== ENTRY TYPE LOT SIZE ADJUSTMENT =====
    entry_type = signal.get('entry_type', 'STANDARD')
    lot_multiplier = get_lot_multiplier(entry_type)
    original_lot_size = lot_size
    lot_size = lot_size * lot_multiplier
    
    # Ensure lot size respects min/max constraints
    min_volume = symbol_info.volume_min
    vol_step = symbol_info.volume_step
    lot_size = max(min_volume, round(lot_size / vol_step) * vol_step)
    
    if abs(lot_size - original_lot_size) > 0.001:
        entry_type_desc = signal.get('entry_type_description', entry_type)
        logger.info(f"📊 Entry Type Adjustment: {entry_type_desc} → Lot: {original_lot_size:.3f} × {lot_multiplier:.2f} = {lot_size:.3f}")
    
    order_type = mt5.ORDER_TYPE_BUY if signal['direction'] == 'BUY' else mt5.ORDER_TYPE_SELL
    
    # ตรวจสอบ Filling Mode (0=FOK, 1=IOC, 2=RETURN) 
    # symbol_info.filling_mode flags: 1=FOK, 2=IOC
    filling_mode = symbol_info.filling_mode
    
    # Default selection based on flags
    if filling_mode & 1: # Supports FOK
        filling_type = mt5.ORDER_FILLING_FOK
    elif filling_mode & 2: # Supports IOC
        filling_type = mt5.ORDER_FILLING_IOC
    else: # Fallback
        filling_type = mt5.ORDER_FILLING_FOK
        
    # ===== STRATEGY SELECTION: TWIN vs STANDARD =====
    # เลือกโหมดอัตโนมัติหรือใช้ config
    trading_mode_lower = config.trading_mode.lower()
    
    if trading_mode_lower == "auto":
        # Auto Mode: เลือกตามเงื่อนไข
        use_twin_trading = False
        strategy_reason = "Standard (Auto)"
        entry_type = signal.get('entry_type', 'STANDARD')
        ai_conf = signal.get('ai_confidence', 0)
        quality = signal.get('quality', 0)
        
        # เงื่อนไขสำหรับ Twin Mode (ตรวจสอบทุกเงื่อนไข):
        # 1. Quality score สูง
        if quality >= config.auto_twin_quality_threshold:
            use_twin_trading = True
            strategy_reason = f"Auto: High Quality ({quality} >= {config.auto_twin_quality_threshold})"
        
        # 2. AI confidence สูง
        if ai_conf >= config.auto_twin_ai_confidence_threshold:
            use_twin_trading = True
            strategy_reason = f"Auto: High AI Confidence ({ai_conf*100:.1f}% >= {config.auto_twin_ai_confidence_threshold*100:.0f}%)"
        
        # 3. Entry type ที่ดี (STRUCTURE_BREAK, CONFLUENCE)
        if entry_type in ['STRUCTURE_BREAK', 'CONFLUENCE']:
            use_twin_trading = True
            strategy_reason = f"Auto: Premium Entry Type ({entry_type})"
        
        # 4. Quality + AI confidence รวมกัน (ถ้ายังไม่เป็น Twin)
        if not use_twin_trading and quality >= 8 and ai_conf >= 0.70:
            use_twin_trading = True
            strategy_reason = f"Auto: Good Quality ({quality}) + Good AI ({ai_conf*100:.1f}%)"
        
    elif trading_mode_lower == "twin":
        # Force Twin Mode
        use_twin_trading = True
        strategy_reason = "Twin Mode (Forced)"
    else:
        # Standard Mode (default)
        use_twin_trading = False
        strategy_reason = "Standard Mode (Forced)"
    
    logger.info(f"🤔 Strategy: {'Twin Trading (Split)' if use_twin_trading else 'Standard (Single)'} | Reason: {strategy_reason}")
    
    min_volume = symbol_info.volume_min
    vol_step = symbol_info.volume_step
    
    if use_twin_trading:
        # --- TWIN TRADING LOGIC ---
        # แบ่ง lot ตาม twin_trailing_ratio
        trailing_lot = float(lot_size) * config.twin_trailing_ratio
        fixed_lot = float(lot_size) * (1.0 - config.twin_trailing_ratio)
        
        # Round to volume step
        trailing_lot = round(trailing_lot / vol_step) * vol_step
        fixed_lot = round(fixed_lot / vol_step) * vol_step
        
        # Ensure minimum volume
        if trailing_lot < min_volume:
            trailing_lot = min_volume
        if fixed_lot < min_volume:
            fixed_lot = min_volume
        
        # Check if we can split safely
        total_split = trailing_lot + fixed_lot
        if total_split > float(lot_size) * 1.5 and float(lot_size) <= min_volume:
            # Cannot split safely, revert to standard
            logger.warning(f"⚠️ Cannot split lot safely. Reverting to Standard Mode.")
            use_twin_trading = False
            entry_type_str = signal.get('entry_type', 'STANDARD')
            quality = int(signal.get('quality', 0))
            entry_short = entry_type_str.replace('_', '').replace(' ', '')[:6].upper()
            comment = f"Standard{entry_short}{quality}"[:32]
            orders_to_open = [
                {"name": "Standard", "lot": float(lot_size), "tp": signal['tp'], "comment": comment, "use_trailing": True}
            ]
        else:
            entry_type_str = signal.get('entry_type', 'STANDARD')
            quality = int(signal.get('quality', 0))
            entry_short = entry_type_str.replace('_', '').replace(' ', '')[:6].upper()
            comment_trailing = f"Twin-Trailing{entry_short}{quality}"[:32]
            comment_fixed = f"Twin-Fixed{entry_short}{quality}"[:32]
            orders_to_open = [
                {"name": "Twin-Trailing", "lot": trailing_lot, "tp": signal['tp'], "comment": comment_trailing, "use_trailing": True},
                {"name": "Twin-Fixed", "lot": fixed_lot, "tp": signal['tp'], "comment": comment_fixed, "use_trailing": False}
            ]
            logger.info(f"📊 Twin Mode: Trailing={trailing_lot:.3f} lot, Fixed={fixed_lot:.3f} lot (Ratio: {config.twin_trailing_ratio})")
    else:
        # --- STANDARD LOGIC ---
        entry_type_str = signal.get('entry_type', 'STANDARD')
        quality = int(signal.get('quality', 0))
        entry_short = entry_type_str.replace('_', '').replace(' ', '')[:6].upper()
        comment = f"Standard{entry_short}{quality}"[:32]
        orders_to_open = [
            {"name": "Standard", "lot": float(lot_size), "tp": signal['tp'], "comment": comment, "use_trailing": True}
        ]
        
    success_count = 0
    
    # Prepare common data for Discord webhooks (before loop)
    discord_color = 0x00ff00 if signal['direction'] == 'BUY' else 0xff0000
    account_info = get_account_info()
    current_balance = account_info.get('balance', 0) if account_info else 0
    current_equity = account_info.get('equity', 0) if account_info else 0
    mg_level = signal.get('martingale_level', 0)
    mg_text = f" (Recovery L{mg_level})" if mg_level > 0 else ""
    entry_type = signal.get('entry_type', 'STANDARD')
    entry_type_desc = signal.get('entry_type_description', entry_type)
    entry_type_priority = signal.get('entry_type_priority', 5)
    lot_multiplier = get_lot_multiplier(entry_type)
    original_lot = signal.get('lot_size', config.lot_size)
    lot_adjustment_text = ""
    if lot_multiplier != 1.0:
        adjustment_pct = (lot_multiplier - 1.0) * 100
        adjustment_sign = "+" if adjustment_pct > 0 else ""
        lot_adjustment_text = f" ({adjustment_sign}{adjustment_pct:.0f}% from {entry_type})"
    zones = []
    if signal.get('in_ob'): zones.append("OrderBlock")
    if signal.get('in_fvg'): zones.append("FVG")
    if signal.get('in_ote'): zones.append("OTE")
    if signal.get('liq_sweep'): zones.append("LiqSweep")
    zones_text = ", ".join(zones) if zones else "None"
    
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
        
        logger.info(f"📤 Sending {order_cfg['name']} Order: {signal['direction']} {order_cfg['lot']} lot (Filling: {filling_type})")
        
        result = mt5.order_send(request)
        
        # Check if result is None
        if result is None:
            error = mt5.last_error()
            logger.error(f"❌ {order_cfg['name']} Order failed: mt5.order_send() returned None. Error: {error}")
            continue
        
        # Retry logic for Unsupported Filling Mode (10030)
        if result.retcode == 10030:
            logger.warning(f"⚠️ Filling mode {filling_type} not supported (10030). Retrying alternatives...")
            alternatives = [mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_RETURN]
            if filling_type in alternatives:
                alternatives.remove(filling_type)
            for alt_fill in alternatives:
                request["type_filling"] = alt_fill
                result = mt5.order_send(request)
                if result is None:
                    error = mt5.last_error()
                    logger.warning(f"⚠️ Retry with {alt_fill} failed: None result. Error: {error}")
                    continue
                if result.retcode == mt5.TRADE_RETCODE_DONE:
                    logger.info(f"✅ Retry success with filling mode {alt_fill}")
                    break
                elif result.retcode != 10030:
                    break
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"❌ {order_cfg['name']} Order failed: {result.retcode} - {result.comment}")
            continue
        
        success_count += 1
        
        # Store entry type for this ticket
        entry_type = signal.get('entry_type', 'STANDARD')
        global ticket_entry_type_map, ticket_signal_map
        ticket_entry_type_map[result.order] = entry_type
        
        # Store signal data for learning (without features - will be added later if available)
        ticket_signal_map[result.order] = {
            'signal': signal.copy(),
            'entry_time': datetime.now().isoformat(),
            'entry_price': price
        }
        
        # Log trade
        if trade_logger:
            trade_logger.log_trade({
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
        
        # Send Discord webhook for this individual order
        tp_display = f"TP {order_cfg['tp']:.2f}" if order_cfg['tp'] > 0 else "NO TP (Runner)"
        discord_fields = [
            {"name": "🎫 Ticket", "value": f"{result.order}", "inline": True},
            {"name": "🧭 Action", "value": f"{signal['direction']} @ {price:.2f}", "inline": True},
            {"name": "📦 Type", "value": f"{order_cfg['name']}", "inline": True},
            {"name": "🎯 SL / TP", "value": f"SL {signal['sl']:.2f} | {tp_display}", "inline": True},
            {"name": "📦 Volume", "value": f"{order_cfg['lot']}{mg_text}{lot_adjustment_text}", "inline": True},
            {"name": "💰 Balance / Equity", "value": f"${current_balance:.2f} / ${current_equity:.2f}", "inline": True},
            {"name": "⚙️ Mode", "value": "Twin Trading" if use_twin_trading else "Standard", "inline": True},
            {"name": "⭐ Quality", "value": f"{signal['quality']}/{QUALITY_MAX_SCORE}", "inline": True},
            {"name": "🧠 AI", "value": f"{signal.get('ai_direction', 'N/A')} ({signal.get('ai_confidence', 0)*100:.1f}%)", "inline": True},
            {"name": "📍 Entry Type", "value": f"{entry_type_desc}\nPriority: {entry_type_priority}/5", "inline": True},
            {"name": "📍 Zones", "value": zones_text, "inline": False},
        ]
        
        send_discord_alert(
            title=f"🚀 NEW TRADE: {signal['direction']} {symbol} - {order_cfg['name']}",
            description=(
                f"✅ **Opened {order_cfg['name']} position**\n"
                f"• Ticket: **{result.order}**\n"
                f"• Symbol: **{symbol}** | Price: **{price:.2f}**\n"
                f"• Lot: **{order_cfg['lot']}** | {tp_display}\n"
                f"• Entry Type: **{entry_type_desc}** (Priority {entry_type_priority}/5)\n"
                f"• Risk: {config.risk_per_trade_percent:.1f}% | Max trades: {config.max_trades}"
            ),
            color=discord_color,
            fields=discord_fields,
            thumbnail="https://i.imgur.com/E8Qf6Zb.png"
        )

    if success_count == 0:
        return False
    
    # Success log (Summary)
    logger.info(f"")
    logger.info(f"{'='*50}")
    if use_twin_trading:
        logger.info(f"🎯 TWIN MODE EXECUTED ({success_count}/{len(orders_to_open)})")
    else:
        logger.info(f"🎯 STANDARD MODE EXECUTED ({success_count}/{len(orders_to_open)})")
    logger.info(f"{'='*50}")
    logger.info(f"   💰 Entry: {price:.2f}")
    logger.info(f"   🛡️ SL: {signal['sl']:.2f}")
    if use_twin_trading and len(orders_to_open) > 1:
        trailing_lot = orders_to_open[0]['lot']
        fixed_lot = orders_to_open[1]['lot']
        logger.info(f"   📈 Twin-Trailing: {trailing_lot:.3f} lot @ TP {signal['tp']:.2f} (SL will trail)")
        logger.info(f"   🔒 Twin-Fixed: {fixed_lot:.3f} lot @ TP {signal['tp']:.2f} (Fixed SL)")
    else:
        logger.info(f"   📦 Lot: {lot_size} (Standard Mode - Aggressive Trailing)")
    
    logger.info(f"   ⭐ Quality: {'★' * signal['quality']}{'☆' * (10 - signal['quality'])} ({signal['quality']}/10)")
    
    # Entry Type Info
    entry_type = signal.get('entry_type', 'STANDARD')
    entry_type_desc = signal.get('entry_type_description', entry_type)
    entry_type_priority = signal.get('entry_type_priority', 5)
    logger.info(f"   📍 Entry Type: {entry_type_desc} (Priority: {entry_type_priority})")
    
    if signal.get('ai_confidence', 0) > 0:
        logger.info(f"   🧠 AI: {signal['ai_direction']} ({signal['ai_confidence']*100:.1f}%)")
    
    if zones: logger.info(f"   📍 Zones: {', '.join(zones)}")
    
    logger.info(f"{'='*50}")
    logger.info(f"")
    
    return True


def manage_trailing_stop():
    """จัดการ Trailing Stop - Uses improved version if available"""
    if not config.use_trailing_stop:
        return
    
    # Use improved trailing stop if available
    if POSITION_MANAGER_AVAILABLE:
        try:
            manage_trailing_stop_improved(config.symbol)
            return
        except Exception as e:
            logger.warning(f"Error using improved trailing stop, falling back to legacy: {e}")
    
    # Legacy implementation
    positions = get_open_positions(config.symbol)
    
    for pos in positions:
        symbol_info = mt5.symbol_info(config.symbol)
        if symbol_info is None:
            continue
        
        point = symbol_info.point
        current_price = mt5.symbol_info_tick(config.symbol).bid if pos.type == mt5.ORDER_TYPE_BUY else mt5.symbol_info_tick(config.symbol).ask
        
        # Check Position Type from comment
        is_twin_trailing = "Twin-Trailing" in pos.comment
        is_twin_fixed = "Twin-Fixed" in pos.comment
        is_standard = "Standard" in pos.comment
        is_runner = "Runner" in pos.comment  # Legacy support
        
        # Twin-Fixed: ไม่ trailing (SL คงที่)
        if is_twin_fixed:
            continue  # Skip trailing for fixed positions
        
        if pos.type == mt5.ORDER_TYPE_BUY:
            profit_pips = (current_price - pos.price_open) / point
            
            # --- RUNNER LOGIC: Breakeven ONLY (Legacy support) ---
            if is_runner:
                # If profit > 30 pips (configurable) and SL is still below Open Price
                if profit_pips >= 30 and pos.sl < pos.price_open:
                    new_sl = pos.price_open + (5 * point) # Breakeven + 5 points
                    modify_sl(pos.ticket, new_sl, pos.tp)
                    logger.info(f"🏃 Runner secured at Breakeven! (Ticket: {pos.ticket})")
                # Runner does NOT trail further
                continue
            
            # --- TWIN-TRAILING: ใช้ trailing stop ปกติ ---
            elif is_twin_trailing:
                new_sl = current_price - (config.trailing_stop_pips * point)
                if profit_pips >= config.trailing_start_pips and new_sl > pos.sl:
                    modify_sl(pos.ticket, new_sl, pos.tp)
                    logger.debug(f"📈 Twin-Trailing SL moved: {new_sl:.2f} (Ticket: {pos.ticket})")
            
            # --- STANDARD: ใช้ aggressive trailing ---
            elif is_standard and config.standard_aggressive_trailing:
                # Aggressive trailing: เร็วกว่า, step น้อยกว่า
                trailing_dist = config.standard_trailing_pips * point
                new_sl = current_price - trailing_dist
                if profit_pips >= config.standard_trailing_start_pips and new_sl > pos.sl:
                    # Check step requirement
                    sl_change = new_sl - pos.sl
                    step_required = config.standard_trailing_step_pips * point
                    if sl_change >= step_required:
                        modify_sl(pos.ticket, new_sl, pos.tp)
                        logger.debug(f"📈 Standard Aggressive Trailing SL: {new_sl:.2f} (Ticket: {pos.ticket})")
            
            # --- LEGACY SCALPER: ใช้ trailing stop ปกติ ---
            else:
                new_sl = current_price - (config.trailing_stop_pips * point)
                if profit_pips >= config.trailing_start_pips and new_sl > pos.sl:
                    modify_sl(pos.ticket, new_sl, pos.tp)

        elif pos.type == mt5.ORDER_TYPE_SELL:
            profit_pips = (pos.price_open - current_price) / point
            
            # --- RUNNER LOGIC: Breakeven ONLY (Legacy support) ---
            if is_runner:
                if profit_pips >= 30 and (pos.sl > pos.price_open or pos.sl == 0):
                    new_sl = pos.price_open - (5 * point) # Breakeven - 5 points
                    modify_sl(pos.ticket, new_sl, pos.tp)
                    logger.info(f"🏃 Runner secured at Breakeven! (Ticket: {pos.ticket})")
                continue
            
            # --- TWIN-TRAILING: ใช้ trailing stop ปกติ ---
            elif is_twin_trailing:
                new_sl = current_price + (config.trailing_stop_pips * point)
                if profit_pips >= config.trailing_start_pips and new_sl < pos.sl:
                    modify_sl(pos.ticket, new_sl, pos.tp)
                    logger.debug(f"📈 Twin-Trailing SL moved: {new_sl:.2f} (Ticket: {pos.ticket})")
            
            # --- STANDARD: ใช้ aggressive trailing ---
            elif is_standard and config.standard_aggressive_trailing:
                # Aggressive trailing: เร็วกว่า, step น้อยกว่า
                trailing_dist = config.standard_trailing_pips * point
                new_sl = current_price + trailing_dist
                if profit_pips >= config.standard_trailing_start_pips and new_sl < pos.sl:
                    # Check step requirement
                    sl_change = pos.sl - new_sl
                    step_required = config.standard_trailing_step_pips * point
                    if sl_change >= step_required:
                        modify_sl(pos.ticket, new_sl, pos.tp)
                        logger.debug(f"📈 Standard Aggressive Trailing SL: {new_sl:.2f} (Ticket: {pos.ticket})")
            
            # --- LEGACY SCALPER: ใช้ trailing stop ปกติ ---
            else:
                new_sl = current_price + (config.trailing_stop_pips * point)
                if profit_pips >= config.trailing_start_pips and new_sl < pos.sl:
                    modify_sl(pos.ticket, new_sl, pos.tp)


def modify_sl(ticket: int, new_sl: float, tp: float):
    """แก้ไข SL"""
    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": ticket,
        "sl": new_sl,
        "tp": tp,
    }
    
    result = mt5.order_send(request)
    
    if result is None:
        error = mt5.last_error()
        logger.error(f"❌ Failed to modify SL: mt5.order_send() returned None. Error: {error}")
        return False
    
    if result.retcode == mt5.TRADE_RETCODE_DONE:
        logger.info(f"📈 Trailing SL moved to {new_sl:.2f}")


# ==============================================================================
# DASHBOARD - BEAUTIFUL UI
# ==============================================================================


def create_progress_bar(value: float, max_val: float = 100, width: int = 20) -> str:
    """สร้าง Progress Bar"""
    filled = int((value / max_val) * width)
    bar = "█" * filled + "░" * (width - filled)
    return bar


def get_trend_arrow(value: float) -> str:
    """Get trend arrow based on value"""
    if value > 0.5:
        return "↑↑"
    elif value > 0:
        return "↑"
    elif value < -0.5:
        return "↓↓"
    elif value < 0:
        return "↓"
    return "→"


def export_dashboard_data(df, signal, ai_direction, ai_confidence, ai_trained, check_count, last_signal, ai_predictor, ai_votes, status_message="", **kwargs):
    """Export dashboard data to JSON file for web dashboard"""
    try:
        account = get_account_info()
        bid, ask = get_current_price(config.symbol)
        positions = get_open_positions(config.symbol)
        _, drawdown = check_max_drawdown()
        win_rate, wins, losses = trade_logger.get_win_rate() if trade_logger else (0, 0, 0)
        daily_pnl = trade_logger.get_daily_pnl() if trade_logger else 0
        
        # Market data
        market_data = {
            'symbol': config.symbol,
            'bid': bid,
            'ask': ask,
            'spread': ask - bid if ask > 0 and bid > 0 else 0
        }
        
        if df is not None and not df.empty:
            market_data['rsi'] = float(df['rsi'].iloc[-1]) if 'rsi' in df.columns else 0
            market_data['atr'] = float(df['atr'].iloc[-1]) if 'atr' in df.columns else 0
            market_data['pd_zone'] = get_premium_discount_zone(df)
            structure_info = get_structure_analysis(df)
            market_data['structure'] = structure_info.get('structure', 'UNKNOWN')
            
            # Calculate ADX and ATR z-score
            try:
                adx_series = ta.trend.adx(df['high'], df['low'], df['close'], window=14)
                market_data['adx'] = float(adx_series.iloc[-1]) if len(adx_series) > 0 else 0
                
                if 'atr' in df.columns:
                    atr_mean = df['atr'].rolling(50).mean().iloc[-1]
                    atr_std = df['atr'].rolling(50).std().iloc[-1]
                    current_atr_val = df['atr'].iloc[-1]
                    if atr_std > 0:
                        market_data['atr_z'] = float((current_atr_val - atr_mean) / atr_std)
                    else:
                        market_data['atr_z'] = 0.0
                else:
                    market_data['atr_z'] = 0.0
                
                # Trend status
                ema_fast = ta.trend.ema_indicator(df['close'], window=8).iloc[-1]
                ema_slow = ta.trend.ema_indicator(df['close'], window=21).iloc[-1]
                ema_diff = (ema_fast - ema_slow) / ema_slow * 100
                is_strong_trend = market_data['adx'] > 40
                is_volatile = market_data['atr_z'] > 1.5
                is_trending_up = ema_diff > 0.2
                is_trending_down = ema_diff < -0.2
                
                if is_strong_trend and is_volatile:
                    market_data['trend_status'] = 'VOLATILE_TREND_UP' if is_trending_up else 'VOLATILE_TREND_DOWN' if is_trending_down else 'HIGH_VOLATILITY'
                elif is_strong_trend:
                    market_data['trend_status'] = 'STRONG_TREND_UP' if is_trending_up else 'STRONG_TREND_DOWN' if is_trending_down else 'TRENDING'
                elif is_volatile:
                    market_data['trend_status'] = 'HIGH_VOLATILITY'
                else:
                    market_data['trend_status'] = 'NORMAL'
            except:
                market_data['adx'] = 0
                market_data['atr_z'] = 0
                market_data['trend_status'] = 'NORMAL'
        else:
            market_data['rsi'] = 0
            market_data['atr'] = 0
            market_data['pd_zone'] = 'N/A'
            market_data['structure'] = 'N/A'
            market_data['adx'] = 0
            market_data['atr_z'] = 0
            market_data['trend_status'] = 'NORMAL'
        
        # AI data
        ai_data = {
            'direction': ai_direction,
            'confidence': float(ai_confidence),
            'trained': ai_trained,
            'timestamp': kwargs.get('ai_timestamp', datetime.now()).isoformat() if kwargs.get('ai_timestamp') else datetime.now().isoformat()
        }
        
        if ai_predictor and hasattr(ai_predictor, 'model_scores'):
            ai_data['models'] = {k: float(v) for k, v in ai_predictor.model_scores.items()}
            ai_data['model_count'] = len([k for k, v in ai_predictor.model_scores.items() if v > 0])
            
            # Get regime if available
            if hasattr(ai_predictor, 'regime_detector'):
                regime_info = ai_predictor.regime_detector.current_regime if hasattr(ai_predictor.regime_detector, 'current_regime') else 'UNKNOWN'
                ai_data['regime'] = regime_info
            else:
                ai_data['regime'] = 'UNKNOWN'
        else:
            ai_data['models'] = {}
            ai_data['model_count'] = 0
            ai_data['regime'] = 'UNKNOWN'
        
        # Positions data
        positions_data = []
        for pos in positions:
            positions_data.append({
                'ticket': pos.ticket,
                'type': 'BUY' if pos.type == 0 else 'SELL',
                'volume': float(pos.volume),
                'price_open': float(pos.price_open),
                'price_current': float(pos.price_current),
                'profit': float(pos.profit),
                'sl': float(pos.sl) if pos.sl > 0 else 0,
                'tp': float(pos.tp) if pos.tp > 0 else 0
            })
        
        # Signal data
        signal_data = None
        if signal:
            signal_data = {
                'direction': signal.get('direction', 'NONE'),
                'quality': signal.get('quality', 0),
                'price': float(signal.get('price', 0)),
                'sl': float(signal.get('sl', 0)),
                'tp': float(signal.get('tp', 0)),
                'entry_type': signal.get('entry_type', 'STANDARD'),
                'entry_type_description': signal.get('entry_type_description', 'STANDARD'),
                'entry_type_priority': signal.get('entry_type_priority', 5)
            }
        
        # Entry type stats
        entry_type_stats = []
        global entry_type_tracker
        if entry_type_tracker:
            best_types = entry_type_tracker.get_best_entry_types(5)
            for et_type, stats in best_types[:5]:
                entry_type_stats.append({
                    'type': et_type,
                    'description': get_entry_type_description(et_type),
                    'win_rate': float(stats.get('win_rate', 0)),
                    'avg_profit': float(stats.get('avg_profit', 0)),
                    'trades': stats.get('trades', 0)
                })
        
        # Martingale info
        martingale_info = kwargs.get('martingale_info')
        if martingale_info:
            martingale_info = {
                'in_recovery': martingale_info.get('in_recovery', False),
                'current_level': martingale_info.get('current_level', 0),
                'next_lot': float(martingale_info.get('next_lot', config.lot_size)),
                'multiplier': float(martingale_info.get('multiplier', 1.0)),
                'consecutive_losses': martingale_info.get('consecutive_losses', 0)
            }
        
        # Advanced info
        advanced_info = kwargs.get('advanced_info', {})
        
        # Compile all data
        dashboard_data = {
            'timestamp': datetime.now().isoformat(),
            'account': {
                'balance': float(account.get('balance', 0)),
                'equity': float(account.get('equity', 0)),
                'profit': float(account.get('profit', 0)),
                'drawdown': float(drawdown),
                'margin': float(account.get('margin', 0)),
                'free_margin': float(account.get('free_margin', 0)),
                'margin_level': float(account.get('margin_level', 0))
            },
            'market': market_data,
            'ai': ai_data,
            'positions': positions_data,
            'signal': signal_data,
            'stats': {
                'win_rate': float(win_rate),
                'wins': wins,
                'losses': losses,
                'daily_pnl': float(daily_pnl),
                'check_count': check_count
            },
            'entry_type_stats': entry_type_stats,
            'martingale_info': martingale_info,
            'advanced_info': advanced_info,
            'status': {
                'can_trade': can_trade()[0],
                'message': status_message
            }
        }
        
        # Write to JSON file
        dashboard_file = Path('dashboard_data.json')
        with open(dashboard_file, 'w', encoding='utf-8') as f:
            json.dump(dashboard_data, f, indent=2, default=str)
        
    except Exception as e:
        # Don't break the bot if export fails
        logger.debug(f"Dashboard export error: {e}")


def print_dashboard(df, signal, ai_direction, ai_confidence, ai_trained, check_count, last_signal, ai_predictor, ai_votes, status_message="", **kwargs):
    """แสดง Dashboard Premium ใน Terminal"""
    try:
        import os
        os.system('cls' if os.name == 'nt' else 'clear')
        
        # Colors (Premium)
        G = "\033[92m"   # Green
        R = "\033[91m"   # Red
        Y = "\033[93m"   # Yellow
        C = "\033[96m"   # Cyan
        M = "\033[95m"   # Magenta
        W = "\033[97m"   # White
        B = "\033[1m"    # Bold
        D = "\033[2m"    # Dim
        X = "\033[0m"    # Reset
        BG_G = "\033[42m" # Green BG
        BG_R = "\033[41m" # Red BG
        
        # Get data
        account = get_account_info()
        balance = account.get('balance', 0)
        equity = account.get('equity', 0)
        profit = account.get('profit', 0)
        bid, ask = get_current_price(config.symbol)
        positions = get_open_positions(config.symbol)
        # Safe dataframe access
        if df is not None and not df.empty:
            rsi = df['rsi'].iloc[-1] if 'rsi' in df.columns else 0
            atr = df['atr'].iloc[-1] if 'atr' in df.columns else 0
            pd_zone = get_premium_discount_zone(df)
            structure_info = get_structure_analysis(df)
            structure = structure_info.get('structure', 'UNKNOWN')
            bull_obs, bear_obs = find_order_blocks(df)
            bull_fvgs, bear_fvgs = find_fvg(df)
            # Price color logic
            try:
                price_color = G if df['close'].iloc[-1] >= df['close'].iloc[-2] else R
            except:
                price_color = W
        else:
             rsi = 0
             atr = 0
             pd_zone = "N/A"
             structure = "N/A"
             bull_obs, bear_obs = [], []
             bull_fvgs, bear_fvgs = [], []
             price_color = W

        can_trade_now, pause_reason = can_trade()
        _, drawdown = check_max_drawdown()
        
        # Get TODAY's win rate and stats for "TODAY STATS" section
        # #region agent log
        import json
        try:
            today_win_rate, today_wins, today_losses = trade_logger.get_today_win_rate() if trade_logger else (0, 0, 0)
            alltime_win_rate, alltime_wins, alltime_losses = trade_logger.get_win_rate() if trade_logger else (0, 0, 0)
            with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a', encoding='utf-8') as f:
                f.write(json.dumps({"id":"log_dashboard_stats","timestamp":int(__import__('time').time()*1000),"location":"gold_smc_ai_bot.py:4963","message":"dashboard getting stats","data":{"today_win_rate":today_win_rate,"today_wins":today_wins,"today_losses":today_losses,"alltime_win_rate":alltime_win_rate,"alltime_wins":alltime_wins,"alltime_losses":alltime_losses},"sessionId":"debug-session","runId":"post-fix","hypothesisId":"A"})+'\n')
        except: pass
        # #endregion
        # FIX: Use get_today_win_rate() for "TODAY STATS" section to match daily_pnl
        win_rate, wins, losses = trade_logger.get_today_win_rate() if trade_logger else (0, 0, 0)
        daily_pnl = trade_logger.get_daily_pnl() if trade_logger else 0
        # #region agent log
        try:
            with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a', encoding='utf-8') as f:
                f.write(json.dumps({"id":"log_dashboard_display","timestamp":int(__import__('time').time()*1000),"location":"gold_smc_ai_bot.py:4964","message":"dashboard displaying stats","data":{"win_rate":win_rate,"wins":wins,"losses":losses,"daily_pnl":daily_pnl},"sessionId":"debug-session","runId":"post-fix","hypothesisId":"A"})+'\n')
        except: pass
        # #endregion
        
        # ═══════════════════════════════════════════════════════════════
        # PREMIUM HEADER
        # ═══════════════════════════════════════════════════════════════
        print(f"\n{C}╔{'═'*62}╗{X}")
        print(f"{C}║{X}  {B}{Y}⚡ GOLD SMC AI BOT v9.0{X}  {D}│{X}  {M}OPTIMIZED EDITION{X}        {C}║{X}")
        print(f"{C}╠{'═'*62}╣{X}")
        
        # Time & Status
        time_str = datetime.now().strftime('%H:%M:%S')
        if can_trade_now:
            status = f"{BG_G}{B} ● TRADING {X}"
        else:
            status = f"{BG_R}{B} ○ PAUSED  {X}"
        print(f"{C}║{X}  {D}⏱{X} {W}{time_str}{X}   {D}│{X}   Loop: {C}#{check_count:,}{X}   {D}│{X}   {status}  {C}║{X}")
        if not can_trade_now and pause_reason:
            # Truncate reason if too long
            reason_display = pause_reason[:58] + "..." if len(pause_reason) > 58 else pause_reason
            print(f"{C}║{X}  {R}{reason_display}{X}{' ' * (60 - len(reason_display))}{C}║{X}")
        print(f"{C}╠{'═'*62}╣{X}")
        
        # Account
        p_color = G if profit >= 0 else R
        dd_color = R if drawdown > 5 else Y if drawdown > 2 else G
        print(f"  {Y}💰 ACCOUNT{X}")
        print(f"  Balance: {G}${balance:,.2f}{X}  │  Equity: {G}${equity:,.2f}{X}")
        print(f"  Floating: {p_color}${profit:+,.2f}{X}  │  Drawdown: {dd_color}{drawdown:.1f}%{X}")
        print(f"{C}{'─'*60}{X}")
        
        # Market + Zone
        zone_color = G if "DISCOUNT" in pd_zone else R if "PREMIUM" in pd_zone else Y
        struct_color = G if "BULL" in structure or "UP" in structure else R if "BEAR" in structure or "DOWN" in structure else Y
        print(f"  {Y}📊 MARKET{X}: {W}{config.symbol}{X}")
        # price_color is already calculated safe
        print(f"  {price_color}Bid: {bid:.2f}  │  Ask: {ask:.2f}{X}  │  Zone: {zone_color}{pd_zone}{X}")
        print(f"  Structure: {struct_color}{structure}{X}  │  RSI: {rsi:.1f}  │  ATR: {atr:.2f}")
        
        # ===== VOLATILE TREND STATUS =====
        if df is not None and not df.empty and len(df) >= 50:
            try:
                # Calculate ADX
                adx_series = ta.trend.adx(df['high'], df['low'], df['close'], window=14)
                adx_value = adx_series.iloc[-1] if len(adx_series) > 0 else 0
                
                # Calculate ATR z-score
                atr_z_value = 0.0
                if 'atr' in df.columns:
                    atr_mean = df['atr'].rolling(50).mean().iloc[-1]
                    atr_std = df['atr'].rolling(50).std().iloc[-1]
                    current_atr_val = df['atr'].iloc[-1]
                    if atr_std > 0:
                        atr_z_value = (current_atr_val - atr_mean) / atr_std
                
                # Calculate EMA diff for trend direction
                ema_fast = ta.trend.ema_indicator(df['close'], window=8).iloc[-1]
                ema_slow = ta.trend.ema_indicator(df['close'], window=21).iloc[-1]
                ema_diff = (ema_fast - ema_slow) / ema_slow * 100
                
                # Determine volatile trend status
                is_strong_trend = adx_value > 40
                is_volatile = atr_z_value > 1.5
                is_trending_up = ema_diff > 0.2
                is_trending_down = ema_diff < -0.2
                
                if is_strong_trend and is_volatile:
                    if is_trending_up:
                        trend_status = f"{G}🔥 VOLATILE TREND UP{X}"
                    elif is_trending_down:
                        trend_status = f"{R}📉 VOLATILE TREND DOWN{X}"
                    else:
                        trend_status = f"{Y}⚡ HIGH VOLATILITY{X}"
                elif is_strong_trend:
                    if is_trending_up:
                        trend_status = f"{G}📈 STRONG TREND UP{X}"
                    elif is_trending_down:
                        trend_status = f"{R}📉 STRONG TREND DOWN{X}"
                    else:
                        trend_status = f"{Y}📊 TRENDING{X}"
                elif is_volatile:
                    trend_status = f"{Y}⚡ HIGH VOLATILITY{X}"
                else:
                    trend_status = f"{C}📊 NORMAL{X}"
                
                # Display volatile trend status
                print(f"  {trend_status}  │  ADX: {Y}{adx_value:.1f}{X}  │  ATR_z: {Y}{atr_z_value:.2f}{X}")
            except Exception as e:
                pass  # Silently fail if calculation error
        
        print(f"{C}{'─'*60}{X}")
        
        # SMC
        print(f"  {Y}🧱 SMC ZONES{X}")
        print(f"  OB: {G}Bull={len(bull_obs)}{X} / {R}Bear={len(bear_obs)}{X}  │  FVG: {G}Bull={len(bull_fvgs)}{X} / {R}Bear={len(bear_fvgs)}{X}")
        print(f"{C}{'─'*60}{X}")
        
        # AI
        print(f"  {Y}🧠 AI PREDICTION{X}")
        if ai_trained:
            ai_color = G if ai_direction == "UP" else R if ai_direction == "DOWN" else Y
            conf_pct = ai_confidence * 100
            conf_bar = f"{G}█{X}" * int(conf_pct / 10) + "░" * (10 - int(conf_pct / 10))
            
            # Update Time
            upd_str = ""
            if kwargs.get('ai_timestamp'):
                ago = (datetime.now() - kwargs.get('ai_timestamp')).total_seconds()
                upd_color = G if ago < 5 else Y if ago < 15 else R
                upd_str = f"  │  Updated: {upd_color}{ago:.1f}s ago{X}"
            
            print(f"  Direction: {ai_color}{ai_direction}{X}  │  Confidence: {conf_bar} {conf_pct:.0f}%{upd_str}")
            print(f"  Thresholds: Quality≥{config.min_quality_score}/{QUALITY_MAX_SCORE}  │  AI≥{config.ai_confidence_threshold*100:.0f}%  │  Max Trades: {config.max_trades}")
            
            # ===== NEW: Show Advanced AI info =====
            if ai_predictor and hasattr(ai_predictor, 'model_scores'):
                trained_models = [k for k, v in ai_predictor.model_scores.items() if v > 0]
                model_count = len(trained_models)
                print(f"  Models: {G}{model_count}{X} active  │  ", end="")
                
                # Show top 3 models
                if ai_predictor.model_scores:
                    top_models = sorted(ai_predictor.model_scores.items(), key=lambda x: x[1], reverse=True)[:3]
                    model_str = " | ".join([f"{m[0]}:{m[1]:.0f}%" for m in top_models])
                else:
                    model_str = "Initializing..."
                print(f"{model_str}")
        else:
            print(f"  {Y}Training...{X}")
        print(f"{C}{'─'*60}{X}")
        
        # ===== NEW: Advanced Features Section =====
        adv_info = kwargs.get('advanced_info', {})
        if adv_info:
            print(f"  {Y}🔬 ADVANCED ANALYSIS{X}")
            
            # Hurst Exponent (Market Condition)
            hurst = adv_info.get('hurst', 0.5)
            hurst_color = G if hurst > 0.55 else R if hurst < 0.45 else Y
            hurst_str = "TRENDING" if hurst > 0.55 else "MEAN-REVERT" if hurst < 0.45 else "RANDOM"
            
            # Order Flow
            buy_pressure = adv_info.get('buy_pressure', 0.5) * 100
            sell_pressure = adv_info.get('sell_pressure', 0.5) * 100
            flow_color = G if buy_pressure > 55 else R if sell_pressure > 55 else Y
            flow_str = "BUY" if buy_pressure > 55 else "SELL" if sell_pressure > 55 else "NEUTRAL"
            
            print(f"  Hurst: {hurst_color}{hurst:.2f} ({hurst_str}){X}  │  Flow: {flow_color}{flow_str}{X} (B:{buy_pressure:.0f}%/S:{sell_pressure:.0f}%)")
            
            # N-BEATS Forecast
            nbeats_target = adv_info.get('nbeats_target', 0)
            nbeats_dir = adv_info.get('nbeats_direction', 'N/A')
            if nbeats_target > 0:
                nb_color = G if nbeats_dir == "UP" else R if nbeats_dir == "DOWN" else Y
                print(f"  N-BEATS: {nb_color}{nbeats_dir}{X} → ${nbeats_target:.2f}")
            
            # Kelly Criterion
            kelly_pct = adv_info.get('kelly_pct', 1.0)
            print(f"  Kelly Risk: {Y}{kelly_pct:.1f}%{X}  │  Optimal Lot: {Y}{adv_info.get('optimal_lot', config.lot_size)}{X}")
            
            print(f"{C}{'─'*60}{X}")
        
        # Today Stats
        daily_color = G if daily_pnl >= 0 else R
        print(f"  {Y}📈 TODAY STATS{X}")
        print(f"  W/L: {G}{wins}W{X}/{R}{losses}L{X}  │  WinRate: {win_rate:.0f}%  │  P/L: {daily_color}${daily_pnl:+.2f}{X}")
        print(f"{C}{'─'*60}{X}")
        
        # Entry Type Statistics
        global entry_type_tracker
        if entry_type_tracker:
            best_types = entry_type_tracker.get_best_entry_types(5)
            if best_types:
                print(f"  {Y}📊 ENTRY TYPE STATS (Top Performers){X}")
                valid_count = 0
                for i, (et_type, stats) in enumerate(best_types[:5], 1):
                    # Skip invalid entry types (like "Scalper", "Runner", "Unknown", "UNKNOWN")
                    if not is_valid_entry_type(et_type):
                        continue
                    valid_count += 1
                    et_desc = get_entry_type_description(et_type)
                    wr = stats.get('win_rate', 0)
                    avg_profit = stats.get('avg_profit', 0)
                    total_trades = stats.get('trades', 0)
                    
                    # Color coding
                    wr_color = G if wr >= 60 else Y if wr >= 50 else R
                    profit_color = G if avg_profit >= 0 else R
                    
                    # Truncate description if too long
                    if len(et_desc) > 20:
                        et_desc = et_desc[:17] + "..."
                    
                    print(f"  {valid_count}. {C}{et_desc}{X}  │  WR: {wr_color}{wr:.0f}%{X}  │  Avg: {profit_color}${avg_profit:+.2f}{X}  │  Trades: {total_trades}")
                if valid_count > 0:
                    print(f"{C}{'─'*60}{X}")
        
        # Martingale Status (from kwargs if provided)
        mg_info = kwargs.get('martingale_info')
        if mg_info:
            if mg_info.get('in_recovery', False):
                mg_color = R
                mg_status = f"RECOVERY MODE (L{mg_info['current_level']})"
            else:
                mg_color = G
                mg_status = "NORMAL"
            next_lot = mg_info.get('next_lot', config.lot_size)
            multiplier = mg_info.get('multiplier', 1.0)
            losses = mg_info.get('consecutive_losses', 0)
            print(f"  {Y}🎯 MARTINGALE{X}")
            print(f"  Mode: {mg_color}{mg_status}{X}  │  Next Lot: {Y}{next_lot}{X} ({multiplier:.1f}x)  │  Losses: {losses}")
            print(f"{C}{'─'*60}{X}")
        
        # Positions
        print(f"  {Y}📂 POSITIONS ({len(positions)}/{config.max_trades}){X}")
        if positions:
            for pos in positions[:3]:
                pos_color = G if pos.profit >= 0 else R
                ptype = "BUY" if pos.type == 0 else "SELL"
                print(f"  {ptype} @ {pos.price_open:.2f}  │  Lot: {pos.volume}  │  {pos_color}${pos.profit:+.2f}{X}")
        else:
            print(f"  {Y}No open positions{X}")
        print(f"{C}{'─'*60}{X}")
        
        # Signal
        if signal:
            sig_color = G if signal['direction'] == 'BUY' else R
            quality = signal.get('quality', 0)
            filled_stars = min(quality, QUALITY_MAX_SCORE)
            stars = "★" * filled_stars + "☆" * max(0, QUALITY_MAX_SCORE - filled_stars)
            print(f"  {sig_color}🎯 SIGNAL: {signal['direction']}{X}")
            print(f"  Quality: {stars} ({quality}/{QUALITY_MAX_SCORE})")
            print(f"  Entry: {signal['price']:.2f}  │  SL: {signal['sl']:.2f}  │  TP: {signal['tp']:.2f}")
            
            # Entry Type Information
            entry_type = signal.get('entry_type', 'STANDARD')
            entry_type_desc = signal.get('entry_type_description', entry_type)
            entry_type_priority = signal.get('entry_type_priority', 5)
            lot_multiplier = get_lot_multiplier(entry_type)
            
            # Priority color
            priority_color = G if entry_type_priority <= 2 else Y if entry_type_priority <= 3 else W
            
            # Lot multiplier display
            lot_adj_text = ""
            if lot_multiplier != 1.0:
                adj_pct = (lot_multiplier - 1.0) * 100
                adj_sign = "+" if adj_pct > 0 else ""
                lot_adj_text = f"  │  Lot Adj: {adj_sign}{adj_pct:.0f}%"
            
            print(f"  Entry Type: {C}{entry_type_desc}{X}  │  Priority: {priority_color}{entry_type_priority}/5{X}{lot_adj_text}")
        else:
            print(f"  {Y}⏳ Scanning for signals... (min: {config.min_quality_score}/{QUALITY_MAX_SCORE}){X}")
        
        print(f"{C}{'─'*60}{X}")
        print(f"  {W}ℹ️  {status_message}{X}")
        print(f"{C}{'═'*60}{X}")
        
        # Version info
        print(f"  {W}v9.0 Ultimate │ Ultra AI: {G}✓{X}  {W}│  Core Features: {G}✓{X}{X}")
        
        print(f"  {W}Press Ctrl+C to stop{X}")
        print("", flush=True)
        
        # Export data for web dashboard
        export_dashboard_data(df, signal, ai_direction, ai_confidence, ai_trained, check_count, last_signal, ai_predictor, ai_votes, status_message, **kwargs)
        
    except Exception as e:
        logger.error(f"Dashboard error: {e}")


# ==============================================================================
# MAIN BOT LOOP
# ==============================================================================

def run_bot():
    """รัน Trading Bot - Ultimate AI Arsenal v9.0"""
    global trade_logger
    
    # Force fast updates
    config.check_interval = 1
    config.dashboard_interval = 1
    
    # Beautiful startup
    if COLORS_AVAILABLE:
        print(f"\n{Fore.CYAN}{'━'*70}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}  ╔{'═'*66}╗{Style.RESET_ALL}")
        print(f"{Fore.CYAN}  ║{Style.RESET_ALL}{Style.BRIGHT}{Fore.WHITE}  🤖 GOLD SMC AI BOT v9.0 - ULTIMATE AI ARSENAL                   {Style.RESET_ALL}{Fore.CYAN}║{Style.RESET_ALL}")
        print(f"{Fore.CYAN}  ║{Style.RESET_ALL}{Fore.YELLOW}     7-Model AI Ensemble + Reinforcement Learning                 {Style.RESET_ALL}{Fore.CYAN}║{Style.RESET_ALL}")
        print(f"{Fore.CYAN}  ║{Style.RESET_ALL}{Fore.GREEN}     LSTM | GRU | RF | Transformer | CNN-LSTM | XGB | LGB         {Style.RESET_ALL}{Fore.CYAN}║{Style.RESET_ALL}")
        print(f"{Fore.CYAN}  ╚{'═'*66}╝{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'━'*70}{Style.RESET_ALL}\n")
    else:
        print("\n" + "🚀"*20)
        print("   GOLD SMC AI BOT v9.0 - ULTIMATE AI ARSENAL")
        print("   7-Model AI: LSTM | GRU | RF | Transformer | CNN-LSTM | XGB | LGB")
        print("🚀"*20 + "\n")
    
    if not connect_mt5():
        return
    
    # Get account info
    account = get_account_info()
    
    logger.info(f"📊 Trading Symbols: {', '.join(config.symbols)}")
    logger.info(f"⏱️ Timeframe: M5")
    logger.info(f"⚡ Check: Every {config.check_interval} second(s)")
    logger.info(f"💎 Min Quality: {config.min_quality_score}/{QUALITY_MAX_SCORE}")
    logger.info(f"📦 Lot Mode: {'Dynamic' if config.use_dynamic_lot else 'Fixed'}")
    logger.info(f"🎯 Risk per Trade: {config.risk_per_trade_percent}%")
    logger.info(f"🛡️ Daily Loss Limit: {config.max_daily_loss_percent}%")
    logger.info(f"🛡️ Max Drawdown: {config.max_drawdown_percent}%")
    logger.info(f"💰 Balance: ${account.get('balance', 0):.2f}")
    logger.info(f"⚡ Leverage: 1:{account.get('leverage', 0)}")
    
    # Initialize Ultimate AI Ensemble
    ai_predictors = {}
    # Disabled/optional components: keep placeholders to avoid NameError when toggled
    price_predictor_lstm_bg = None
    volatility_predictor_bg = None
    confluence_engine = None
    
    # ===== REMOVED: AISmartPositionManager and IndicatorConfluenceEngine =====
    # These were using old LSTM models that cause errors
    # Using MartingaleManager and BreakevenManager instead
    
    # Initialize Martingale Manager (global or per symbol?) - keeping global for now
    # NOTE: MartingaleManager is not implemented - using built-in risk management instead
    martingale_manager = None
    # if ADVANCED_AI_AVAILABLE:
    #     try:
    #         from advanced_ai import MartingaleManager
    #         martingale_manager = MartingaleManager(...)
    #     except ImportError:
    #         pass
    
    # Initialize Breakeven Manager (global or per symbol?) - keeping global for now
    # NOTE: BreakevenManager is not implemented - using position_manager trailing stop instead
    breakeven_manager = None
    # if ADVANCED_AI_AVAILABLE:
    #     try:
    #         from advanced_ai import BreakevenManager
    #         breakeven_manager = BreakevenManager(...)
    #     except ImportError:
    #         pass
    
    # Initialize Advanced AI Components PER SYMBOL
    dynamic_confidences = {}
    trend_strength_ais = {}
    entry_timers = {}
    mtf_analyzers = {}
    
    # Initialize Entry Queue Manager
    entry_queue_manager = None
    if config.use_entry_queue and ENTRY_QUEUE_AVAILABLE and EntryQueueManager:
        entry_queue_manager = EntryQueueManager(
            max_size=config.queue_max_size,
            timeout_seconds=config.queue_signal_timeout
        )
        logger.info(f"📥 Entry Queue: Enabled (Max: {config.queue_max_size}, Timeout: {config.queue_signal_timeout}s)")
    elif config.use_entry_queue:
        logger.warning("⚠️ Entry Queue requested but EntryQueueManager not available, using direct execution")
    
    # Initialize components for each symbol
    for sym in config.symbols:
        logger.info(f"⚙️ Initializing AI for {sym}...")
        if DEEP_LEARNING_AVAILABLE:
            # Use Ultra AI Predictor (State-of-the-Art) if available
            if ULTRA_AI_AVAILABLE:
                ai_predictors[sym] = UltraAIPredictor(lookback=config.lstm_lookback)
                logger.info(f"   🚀 {sym}: Ultra AI (XGBoost, LightGBM, CatBoost, TCN, Variants, MetaLearner, Prophet)")
                
                # ===== TRY TO LOAD SAVED MODELS FIRST =====
                try:
                    model_path = f"models/{sym.replace('.', '_')}"
                    if ai_predictors[sym].load_models(model_path):
                        logger.info(f"   💾 Loaded saved models for {sym}")
                    else:
                        logger.info(f"   📝 Will train new models for {sym}")
                except Exception as e:
                    logger.warning(f"   ⚠️ Could not load models: {e}")
                
            else:
                ai_predictors[sym] = UltimateEnsemble(lookback=config.lstm_lookback)
                logger.info(f"   🧠 {sym}: Ultimate Ensemble (LSTM, GRU, RF)")
            
            # ===== TRAIN INTERVAL: 30 min for all (reduce unnecessary retraining) =====
            ai_predictors[sym].train_interval = 1800  # 30 minutes
            
        if ADVANCED_AI_AVAILABLE:
            # ===== DISABLED: Advanced AI components not implemented =====
            # These classes are not available - using built-in features instead
            # dynamic_confidences[sym] = DynamicConfidenceAI()
            # trend_strength_ais[sym] = TrendStrengthAI()
            # entry_timers[sym] = OptimalEntryTimer()
            # mtf_analyzer = MultiTimeframeAnalyzer(sym)
            # mtf_analyzers[sym] = mtf_analyzer
            pass
    
    logger.info("🚀 Advanced AI Components Initialized for ALL symbols")
    
    send_discord_alert(
        title="🤖 BOT STARTED",
        description="Gold SMC AI Bot v9.0 is now running.",
        color=0x0000ff, # Blue
        fields=[
             {"name": "Symbol", "value": str(config.symbols), "inline": False},
             {"name": "Mode", "value": "Scalping (No MTF Filter)", "inline": True}
        ]
    )
    
    check_count = 0
    last_dashboard_time = 0
    
    # Status tracking per symbol
    symbol_statuses = {sym: {'price': 0.0, 'ai': 'NEUTRAL', 'conf': 0.0, 'zone': 'WAIT'} for sym in config.symbols}
    last_status_message = "Initializing..."
    last_signal_processed = None 
    last_signal = None  # Tracking executed signal
    last_signal_time = None # Tracking time of last signal
    ai_votes = {} # Tracking votes
    
    # Store last positions per symbol for closed trade detection
    last_positions_per_symbol = {sym: set() for sym in config.symbols}

    try:
        # Entry Queue Manager (must be in try block for nested functions to access)
        # Already initialized above, but ensure it's accessible
        
        # Loop Variables
        last_check_time = 0
        last_dashboard_time = 0
        
        # Timing for tasks
        last_market_data_time = 0
        market_data_interval = 2 # Update price/indicators every 2 seconds
        
        last_ai_time = 0
        ai_interval = 0 # Continuous analysis (as fast as possible)
        
        # Threading Control
        is_updating_market = False
        market_thread = None
        
        is_analyzing_ai = False
        ai_thread = None
        
        # Shared State (Data passed between threads)
        cached_df = None
        cached_ai_data = {"direction": "NEUTRAL", "conf": 0, "trained": False}
        status_message = "Initializing..."
        
        # Init variables for threaded access
        ai_direction = "NEUTRAL" 
        ai_confidence = 0.0
        
        # Force immediate first run
        last_market_data_time = 0
        last_ai_time = 0

        # ======================================================================
        # TASK 1: Market Data & Indicators (Fast Update)
        # ======================================================================
        def market_data_task():
            nonlocal cached_df, is_updating_market, last_market_data_time
            nonlocal last_positions_per_symbol
            
            try:
                is_updating_market = True
                
                # Global Account Info Synced here for frequently used data
                account_bg = get_account_info()
                if trade_logger and account_bg:
                    trade_logger.sync_balance(account_bg['balance'])

                # Loop symbols (Fast updates for indicators/price)
                for symbol in config.symbols:
                    # Update global config symbol for compatibility
                    config.symbol = symbol 
                    
                    # 1. Get Candles
                    df_bg = get_candles(symbol, config.timeframe, 500)
                    if df_bg is None:
                        continue
                    
                    # 2. Calculate Indicators
                    df_bg = calculate_indicators(df_bg)
                    
                    # 3. Update Shared Cache (Atomic)
                    cached_df = df_bg.copy()
                    
                    # 4. Check Closed Trades (Fast check)
                    current_positions = set(p.ticket for p in get_open_positions(symbol))
                    closed_tickets = last_positions_per_symbol[symbol] - current_positions
                    
                    if closed_tickets:
                        threading.Thread(target=process_closed_trades, args=(symbol, closed_tickets)).start()
                    
                    last_positions_per_symbol[symbol] = current_positions
                    
                    # 5. Manage Open Trades (Breakeven / Trailing)
                    # We run this here to ensure responsive trade management
                    if breakeven_manager:
                        positions = get_open_positions(symbol)
                        for pos in positions:
                            tick = mt5.symbol_info_tick(symbol)
                            if tick:
                                check_price = tick.bid if pos.type == 0 else tick.ask
                                point = mt5.symbol_info(symbol).point
                                be_result = breakeven_manager.check_breakeven(pos, check_price, point)
                                if be_result['should_modify']:
                                    request = {"action": mt5.TRADE_ACTION_SLTP, "position": pos.ticket, "sl": be_result['new_sl'], "tp": pos.tp}
                                    mt5.order_send(request)
                                    logger.info(f"🛡️ {symbol} - {be_result['reason']} - SL moved to {be_result['new_sl']}")

                    manage_trailing_stop()

            except Exception as e:
                logger.error(f"Market Data Thread Error: {e}")
            finally:
                is_updating_market = False

        def process_closed_trades(symbol, closed_tickets):
            """Helper to process closed trades without blocking market thread"""
            global entry_type_tracker, trade_result_learner, ticket_signal_map, ai_predictors
            # Copy of the closed trade logic from previous version
            try:
                for ticket in closed_tickets:
                    # Logic to handle closed trades
                    try:
                        # Look back 30 days to ensure we catch the deals even for swing trades
                        from_date = datetime.now() - timedelta(days=30)
                        to_date = datetime.now() + timedelta(hours=1)
                        deals = mt5.history_deals_get(from_date, to_date, position=ticket)
                        
                        if deals is None:
                            logger.error(f"❌ Failed to get deals for ticket {ticket}: {mt5.last_error()}")
                        elif len(deals) > 0:
                            trade_profit = sum(deal.profit + deal.swap + deal.commission 
                                             for deal in deals 
                                             if deal.type != mt5.DEAL_TYPE_BALANCE and deal.type != mt5.DEAL_TYPE_CREDIT)
                            trade_volume = deals[-1].volume if deals else config.lot_size
                            
                            # Determine if closed by TP or SL
                            close_reason = "UNKNOWN"
                            last_deal = deals[-1] if deals else None
                            if last_deal:
                                if last_deal.reason == mt5.DEAL_REASON_TP:
                                    close_reason = "TP"
                                elif last_deal.reason == mt5.DEAL_REASON_SL:
                                    close_reason = "SL"
                                elif last_deal.reason == mt5.DEAL_REASON_SO:
                                    close_reason = "SO"  # Stop Out
                                else:
                                    close_reason = "MANUAL"
                            
                            # Extract entry type from ticket mapping
                            global ticket_entry_type_map
                            entry_type = ticket_entry_type_map.get(ticket, "UNKNOWN")
                            
                            # Clean up mapping (remove old entries to prevent memory leak)
                            if ticket in ticket_entry_type_map:
                                del ticket_entry_type_map[ticket]
                            
                            # Fallback: Try to parse from deal comment if available
                            if entry_type == "UNKNOWN":
                                try:
                                    # Check if deal has comment
                                    for deal in deals:
                                        if hasattr(deal, 'comment') and deal.comment:
                                            comment = deal.comment
                                            # Parse comment: New format "SMC{entry_short}S{quality}" or "SMC{entry_short}R{quality}"
                                            # Old format: "SMC_AI {entry_type} {type} Q{quality}"
                                            if comment.startswith("SMC") and len(comment) > 3:
                                                # New format: SMCSTANDAS7 or SMCAIHIGHS10
                                                # Extract entry type abbreviation (6 chars after SMC, before S/R)
                                                if 'S' in comment[3:] or 'R' in comment[3:]:
                                                    # Find S or R position (first occurrence after SMC)
                                                    s_pos = comment.find('S', 3)
                                                    r_pos = comment.find('R', 3)
                                                    type_pos = min(s_pos, r_pos) if s_pos > 0 and r_pos > 0 else (s_pos if s_pos > 0 else r_pos)
                                                    
                                                    if type_pos > 3:
                                                        entry_abbr = comment[3:type_pos]
                                                        # Map abbreviations to full entry types
                                                        entry_type_map = {
                                                            "STAND": "STANDARD",
                                                            # ⚡ REMOVED: "AIHIGH" และ "AI" - ลบออกเพราะทำให้ขาดทุนทุกครั้ง
                                                            # "AIHIGH": "AI_HIGH_CONFIDENCE",
                                                            # "AI": "AI_HIGH_CONFIDENCE",
                                                            "STRUCT": "STRUCTURE_BREAK",
                                                            "STRUC": "STRUCTURE_BREAK",
                                                            "TREND": "TREND_FOLLOWING",
                                                            "ORDER": "ORDER_BLOCK",
                                                            "MOMEN": "MOMENTUM",
                                                            "CONFL": "CONFLUENCE",
                                                            "SIDEW": "SIDEWAY"
                                                        }
                                                        entry_type_candidate = entry_type_map.get(entry_abbr, "STANDARD")
                                                        
                                                        # Validate entry type
                                                        if is_valid_entry_type(entry_type_candidate):
                                                            entry_type = entry_type_candidate
                                                        else:
                                                            entry_type = "STANDARD"
                                                        break
                                            elif "SMC_AI" in comment:
                                                # Old format: "SMC_AI {entry_type} {type} Q{quality}"
                                                parts = comment.split()
                                                if len(parts) >= 3 and parts[0] == "SMC_AI":
                                                    parsed_entry_type = parts[1]  # Extract entry type
                                                    # Validate entry type
                                                    if is_valid_entry_type(parsed_entry_type):
                                                        entry_type = parsed_entry_type
                                                    else:
                                                        entry_type = "STANDARD"  # Use STANDARD for invalid types
                                                    break
                                except Exception as e:
                                    logger.debug(f"Could not extract entry type from comment: {e}")
                            
                            # If still unknown, use STANDARD
                            if entry_type == "UNKNOWN":
                                entry_type = "STANDARD"
                            
                            profit_color = Fore.GREEN if trade_profit >= 0 else Fore.RED
                            logger.info(f"📝 Trade #{ticket} ({symbol}) closed: {profit_color}${trade_profit:+.2f}{Style.RESET_ALL} (Vol: {trade_volume})")
                            
                            # Determine actual direction from profit and trade direction
                            # Get trade direction from deals
                            trade_direction = None
                            entry_price = None
                            exit_price = None
                            try:
                                # Get position info before it's closed
                                position = mt5.positions_get(ticket=ticket)
                                if position and len(position) > 0:
                                    trade_direction = "BUY" if position[0].type == 0 else "SELL"
                                    entry_price = position[0].price_open
                                    exit_price = deals[-1].price if deals else None
                            except:
                                # Fallback: try to infer from deals
                                if deals:
                                    buy_deals = [d for d in deals if d.type in [mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_BUY_MARKET]]
                                    sell_deals = [d for d in deals if d.type in [mt5.DEAL_TYPE_SELL, mt5.DEAL_TYPE_SELL_MARKET]]
                                    if buy_deals and len(buy_deals) > len(sell_deals):
                                        trade_direction = "BUY"
                                        entry_price = buy_deals[0].price if buy_deals else None
                                    elif sell_deals:
                                        trade_direction = "SELL"
                                        entry_price = sell_deals[0].price if sell_deals else None
                            
                            # Calculate actual direction from price movement
                            actual_direction = "NEUTRAL"
                            if entry_price and exit_price and trade_direction:
                                price_change = (exit_price - entry_price) / entry_price
                                if trade_direction == "BUY":
                                    if price_change > 0.0003:  # 0.03% up
                                        actual_direction = "UP"
                                    elif price_change < -0.0003:  # 0.03% down
                                        actual_direction = "DOWN"
                                else:  # SELL
                                    if price_change < -0.0003:  # Price down = good for SELL
                                        actual_direction = "DOWN"
                                    elif price_change > 0.0003:  # Price up = bad for SELL
                                        actual_direction = "UP"
                            elif trade_profit > 0:
                                # Fallback: profit = correct direction
                                actual_direction = "UP" if trade_direction == "BUY" else "DOWN"
                            elif trade_profit < 0:
                                # Loss = wrong direction
                                actual_direction = "DOWN" if trade_direction == "BUY" else "UP"
                            
                            # Update Entry Type Tracker
                            entry_stats = None
                            if entry_type_tracker:
                                entry_type_tracker.update(entry_type, trade_profit)
                                entry_stats = entry_type_tracker.get_statistics(entry_type)
                                logger.info(f"   📊 Entry Type: {entry_type} | Win Rate: {entry_stats.get('win_rate', 0):.1f}% | Avg Profit: ${entry_stats.get('avg_profit', 0):.2f}")
                            
                            # Full Learning System - Learn from trade result
                            global trade_result_learner, ticket_signal_map, ai_predictors, continuous_accuracy_tracker
                            if trade_result_learner and ticket in ticket_signal_map:
                                signal_data = ticket_signal_map[ticket]['signal']
                                # Get features from signal (stored when trade opened)
                                entry_features = signal_data.get('entry_features')
                                
                                trade_result_learner.record_trade_result(
                                    ticket=ticket,
                                    signal=signal_data,
                                    actual_profit=trade_profit,
                                    actual_direction=actual_direction,
                                    entry_features=entry_features
                                )
                                
                                # Continuous Accuracy Tracking
                                predicted_direction = signal_data.get('ai_direction', 'NEUTRAL')
                                entry_type = signal_data.get('entry_type', 'STANDARD')
                                if continuous_accuracy_tracker:
                                    # Get regime from signal or current market
                                    regime = None
                                    try:
                                        if symbol in ai_predictors:
                                            ai_predictor = ai_predictors[symbol]
                                            if hasattr(ai_predictor, 'regime_detector'):
                                                # Use cached_df if df_analysis not available
                                                try:
                                                    df_for_regime = df_analysis if 'df_analysis' in locals() else (cached_df if 'cached_df' in globals() else None)
                                                except NameError:
                                                    df_for_regime = cached_df if 'cached_df' in globals() else None
                                                regime_info = ai_predictor.regime_detector.detect(df_for_regime) if df_for_regime is not None else {}
                                                regime = regime_info.get('regime')
                                    except:
                                        pass
                                    
                                    entry_time = datetime.fromisoformat(ticket_signal_map[ticket].get('entry_time', datetime.now().isoformat()))
                                    continuous_accuracy_tracker.record_prediction(
                                        predicted=predicted_direction,
                                        actual=actual_direction,
                                        regime=regime,
                                        entry_type=entry_type,
                                        timestamp=entry_time
                                    )
                                
                                # Adaptive Model Weighting + Reinforcement Learning - Update model weights based on performance
                                ai_predictions_dict = signal_data.get('ai_predictions', {})
                                ai_confidences_dict = {}  # Extract confidences if available
                                
                                if ai_predictions_dict and symbol in ai_predictors:
                                    ai_predictor = ai_predictors.get(symbol)
                                    if ai_predictor and hasattr(ai_predictor, 'update_from_trade_result'):
                                        try:
                                            # Get confidences from prediction history if available
                                            if hasattr(ai_predictor, 'prediction_history') and ai_predictor.prediction_history:
                                                last_pred = ai_predictor.prediction_history[-1]
                                                if 'confidences' in last_pred:
                                                    ai_confidences_dict = last_pred['confidences']
                                            
                                            # Update with reinforcement learning (profit as reward)
                                            ai_predictor.update_from_trade_result(
                                                ai_predictions_dict, 
                                                actual_direction,
                                                profit=trade_profit,
                                                confidences=ai_confidences_dict
                                            )
                                            logger.info(f"   🔄 RL Learning: Updated adaptive weights (Reward: ${trade_profit:+.2f})")
                                        except Exception as e:
                                            logger.debug(f"Adaptive weight update error: {e}")
                                
                                # Trigger online learning update (every 10 trades or when buffer is full)
                                if len(trade_result_learner.learning_buffer) >= trade_result_learner.min_trades_for_learning:
                                    # Get AI predictor for this symbol
                                    if symbol in ai_predictors:
                                        ai_predictor_bg = ai_predictors[symbol]
                                        try:
                                            # Update models with trade results
                                            success = trade_result_learner.update_models(ai_predictor_bg)
                                            if success:
                                                logger.info(f"🧠 Full Learning: Updated models from {len(trade_result_learner.learning_buffer)} trades")
                                                learning_stats = trade_result_learner.get_learning_stats()
                                                logger.info(f"   📊 Learning Stats: {learning_stats.get('learning_updates', 0)} updates | Accuracy: {learning_stats.get('prediction_accuracy', 0):.1f}%")
                                        except Exception as e:
                                            logger.debug(f"Online learning update error: {e}")
                                
                                # Clean up
                                if ticket in ticket_signal_map:
                                    del ticket_signal_map[ticket]
                            
                            # Get Entry Type Description
                            entry_type_desc = get_entry_type_description(entry_type)
                            
                            # Send Discord Alert - Simple Format (TP/SL only)
                            if close_reason in ["TP", "SL"]:
                                try:
                                    acc_info = get_account_info()
                                    curr_bal = acc_info.get('balance', 0) if acc_info else 0
                                    
                                    res_emoji = "✅" if close_reason == "TP" else "❌"
                                    res_color = 0x00ff00 if close_reason == "TP" else 0xff0000
                                    
                                    send_discord_alert(
                                        title=f"{res_emoji} Trade Closed: {close_reason}",
                                        description=(
                                            f"**{close_reason} Hit**\n"
                                            f"• ยอดทั้งหมด: **${curr_bal:.2f}**\n"
                                            f"• ยอดที่ได้/เสีย: **${trade_profit:+.2f}**\n"
                                            f"• Lot: **{trade_volume}**\n"
                                            f"• Ticket: **{ticket}**"
                                        ),
                                        color=res_color,
                                        fields=[],
                                        thumbnail="https://i.imgur.com/E8Qf6Zb.png"
                                    )
                                except: pass
                            
                            if trade_logger: 
                                # #region agent log
                                import json
                                try:
                                    with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a', encoding='utf-8') as f:
                                        f.write(json.dumps({"id":f"log_before_close_{ticket}","timestamp":int(__import__('time').time()*1000),"location":"gold_smc_ai_bot.py:5805","message":"about to call log_trade_close","data":{"ticket":ticket,"trade_profit":trade_profit,"symbol":symbol},"sessionId":"debug-session","runId":"run1","hypothesisId":"C"})+'\n')
                                except: pass
                                # #endregion
                                trade_logger.log_trade_close(ticket, trade_profit)
                                logger.info(f"   [Debug] Logged to TradeLogger. Win: {trade_profit >= 0}")
                            
                            if martingale_manager:
                                logger.info(f"   [Debug] Updating Martingale Manager... Profit: {trade_profit}")
                                martingale_manager.record_trade(trade_profit, trade_volume)
                                mg_status = martingale_manager.get_status_info()
                                logger.info(f"   [Debug] Martingale Status: {mg_status}")
                                
                                if mg_status['in_recovery']:
                                    # Reset signal tracking logic
                                    nonlocal last_signal_time, last_signal
                                    last_signal_time = None
                                    last_signal = None
                                    logger.info(f"🔄 Signal tracking reset - Bot will immediately search for new entry!")
                        else:
                            logger.warning(f"⚠️ No deals found for ticket {ticket}")

                    except Exception as e:
                        logger.debug(f"Error getting trade history: {e}")
                    
                    if breakeven_manager: breakeven_manager.reset_position(ticket)

            except Exception as e:
                logger.error(f"Closed Trade Processing Error: {e}")

        # ======================================================================
        # TASK 2: AI Analysis & Signals (Slow / Heavy Update)
        # ======================================================================
        def ai_task():
            nonlocal cached_df, cached_ai_data, status_message, is_analyzing_ai, last_ai_time
            nonlocal last_signal_processed, last_signal, last_signal_time, last_status_message
            nonlocal ai_direction, ai_confidence, entry_queue_manager
            
            try:
                is_analyzing_ai = True
                
                # Check prerequisites
                if cached_df is None:
                    status_message = "Waiting for market data..."
                    return

                # Work on a COPY of the latest data
                df_analysis = cached_df.copy()
                
                for symbol in config.symbols:
                    config.symbol = symbol
                    
                    # Retrieve Components (only active ones)
                    ai_predictor_bg = ai_predictors.get(symbol)
                    dynamic_confidence_bg = dynamic_confidences.get(symbol)
                    trend_strength_ai_bg = trend_strength_ais.get(symbol)
                    entry_timer_bg = entry_timers.get(symbol)
                    mtf_analyzer_bg = mtf_analyzers.get(symbol)
                    
                    ai_dir_bg = "NEUTRAL"
                    ai_conf_bg = 0.0

                    app_log = logging.getLogger('root')
                    
                    # 1. AI PREDICTION & TRAINING
                    if DEEP_LEARNING_AVAILABLE and ai_predictor_bg:
                         # Load models first if needed
                         if not ai_predictor_bg.is_trained and hasattr(ai_predictor_bg, 'load_models'):
                             if ai_predictor_bg.load_models():
                                 ai_predictor_bg.train_interval = 1800
                                 ai_predictor_bg.last_train_time = datetime.now()
                         
                         # Check if we need to train (First time or Retrain)
                         should_train = not ai_predictor_bg.is_trained
                         should_retrain = ai_predictor_bg.is_trained and ai_predictor_bg.should_retrain()
                         
                         # Self-Improvement: Check performance-based retrain
                         should_retrain_perf = False
                         if ai_predictor_bg.is_trained and hasattr(ai_predictor_bg, 'should_retrain_by_performance'):
                             should_retrain_perf = ai_predictor_bg.should_retrain_by_performance()
                             if should_retrain_perf:
                                 logger.info(f"🔄 Self-Improvement: Accuracy dropped, triggering retrain for {symbol}")
                         
                         if should_train or should_retrain or should_retrain_perf:
                            # Use 10000-15000 candles for better accuracy (optimal balance)
                            # More data = better patterns, but slower training
                            # 10000-15000 is optimal: good accuracy without being too slow
                            candles_count = 12000  # Optimal: 2.4x more data than 5000
                            logger.info(f"🧠 Fetching DEEP history ({candles_count} candles) for AI training on {symbol}...")
                            df_deep = get_candles(symbol, config.timeframe, candles_count)
                            
                            if df_deep is not None and len(df_deep) > 2000:
                                if should_train:
                                    last_status_message = f"Training AI models for {symbol} (Deep Load)..."
                                    logger.info(f"💪 Training AI for {symbol} (Deep Load)...")
                                    print(f"\n{'='*60}")
                                    print(f"🧠 TRAINING AI MODELS FOR {symbol}")
                                    print(f"{'='*60}")
                                    ai_predictor_bg.train(df_deep, epochs=20, verbose=True)
                                elif should_retrain:
                                    is_training = getattr(ai_predictor_bg, 'is_training', False)
                                    if not is_training and hasattr(ai_predictor_bg, 'train_background'):
                                        logger.info(f"🔄 Background retrain for {symbol} with Deep Data...")
                                        ai_predictor_bg.train_background(df_deep, epochs=5)
                            else:
                                logger.warning(f"⚠️ Failed to load deep history for {symbol}, using recent data...")
                                # Fallback to recent data if heavy load fails
                                if should_train:
                                    print(f"\n{'='*60}")
                                    print(f"🧠 TRAINING AI MODELS FOR {symbol} (Using Recent Data)")
                                    print(f"{'='*60}")
                                    ai_predictor_bg.train(df_analysis, epochs=20, verbose=True)

                         # Predict using standard data (Fast)
                         prediction = ai_predictor_bg.predict(df_analysis)
                         ai_predictions_dict = {}  # Store individual model predictions for learning
                         entry_features_for_learning = None  # Store features for learning
                         if prediction:
                             if isinstance(prediction, tuple):
                                 ai_dir_bg, ai_conf_bg, pred_details = prediction
                                 # Extract individual model predictions if available
                                 if isinstance(pred_details, dict):
                                     ai_predictions_dict = pred_details.get('votes', {})
                             else:
                                 ai_dir_bg = prediction['direction']
                                 ai_conf_bg = prediction['confidence']
                                 if isinstance(prediction, dict):
                                     ai_predictions_dict = prediction.get('votes', {})
                         
                         # Extract entry features for learning (if AI predictor is trained)
                         if ai_predictor_bg and ai_predictor_bg.is_trained and hasattr(ai_predictor_bg, 'feature_engine'):
                             try:
                                 # Create features from current data
                                 features = ai_predictor_bg.feature_engine.create_features(df_analysis)
                                 # Normalize features (use expected features if available)
                                 expected_features = None
                                 if hasattr(ai_predictor_bg.feature_engine, 'trained_feature_names'):
                                     expected_features = ai_predictor_bg.feature_engine.trained_feature_names
                                 scaled_features = ai_predictor_bg.feature_engine.normalize(features, expected_features=expected_features)
                                 # Get the last row (most recent features) as entry features
                                 if len(scaled_features) > 0:
                                     entry_features_for_learning = scaled_features[-1:].flatten()  # Flatten to 1D array
                             except Exception as e:
                                 logger.debug(f"Could not extract entry features: {e}")
                                 entry_features_for_learning = None
                                 
                    # Update Locals
                    ai_direction = ai_dir_bg
                    ai_confidence = ai_conf_bg
                    
                    # Update Shared Cache
                    cached_ai_data = {
                        "direction": ai_dir_bg, 
                        "conf": ai_conf_bg, 
                        "trained": True,
                        "timestamp": datetime.now(),
                        "predictions": ai_predictions_dict  # Store for learning
                    }

                    # Update Status Dictionary
                    pd_zone = get_premium_discount_zone(df_analysis)
                    symbol_statuses[symbol]['ai'] = ai_dir_bg
                    symbol_statuses[symbol]['conf'] = ai_conf_bg * 100
                    symbol_statuses[symbol]['zone'] = pd_zone
                    
                    # 2. ADVANCED SCORING & SIGNALS
                    if ADVANCED_AI_AVAILABLE:
                        # Train peripherals (LSTM models disabled - only train what's active)
                        if trend_strength_ai_bg and not trend_strength_ai_bg.is_trained: trend_strength_ai_bg.train(df_analysis)

                    if ai_predictor_bg.is_trained:
                        last_status_message = f"AI analyzing {symbol}..."
                        if dynamic_confidence_bg:
                            res = dynamic_confidence_bg.adjust_confidence(ai_conf_bg, df_analysis)
                            ai_conf_bg = res['adjusted']

                    # 3. SIGNAL GENERATION
                    can_trade_now_sym, _ = can_trade()
                    
                    current_quality_threshold = config.min_quality_score
                    current_ai_threshold = config.ai_confidence_threshold
                    
                    # Self-Improvement: Auto-adjust thresholds based on performance
                    if ai_predictor_bg and ai_predictor_bg.is_trained and hasattr(ai_predictor_bg, 'auto_adjust_thresholds'):
                        try:
                            adjusted_threshold = ai_predictor_bg.auto_adjust_thresholds(config.ai_confidence_threshold)
                            if abs(adjusted_threshold - config.ai_confidence_threshold) > 0.01:
                                current_ai_threshold = adjusted_threshold
                                logger.debug(f"🔄 Self-Improvement: Adjusted AI threshold to {current_ai_threshold*100:.0f}%")
                        except:
                            pass
                    
                    is_recovery_mode = False
                    if martingale_manager and martingale_manager.is_in_recovery_mode():
                        is_recovery_mode = True
                        current_quality_threshold = martingale_manager.get_recovery_quality_threshold(config.min_quality_score)
                        current_ai_threshold = martingale_manager.get_recovery_ai_threshold(config.ai_confidence_threshold)
                        last_status_message = f"🔁 RECOVERY MODE: Looking for entry (Q>={current_quality_threshold}, AI>={current_ai_threshold*100:.0f}%)"

                    signal = None
                    if can_trade_now_sym:
                        signal = generate_signals(df_analysis, ai_dir_bg, ai_conf_bg, current_quality_threshold, current_ai_threshold)
                        
                        if signal is None and is_recovery_mode and martingale_manager:
                             # Aggressive Recovery Attempt
                             signal = generate_signals(df_analysis, ai_dir_bg, ai_conf_bg, quality_threshold=4, ai_threshold=0.40)
                             if signal: signal['recovery_aggressive'] = True

                        if signal:
                            # Store AI predictions and features for learning
                            signal['ai_predictions'] = ai_predictions_dict
                            signal['entry_features'] = entry_features_for_learning  # Store for learning
                            # Apply Enhancements
                            if price_predictor_lstm_bg and price_predictor_lstm_bg.is_trained:
                                pred = price_predictor_lstm_bg.predict_prices(df_analysis)
                                if pred['direction'] == signal['direction']: 
                                    signal['ai_target_price'] = pred['target_price']
                                    signal['stars'] = min(5, signal.get('stars',3)+1)
                            
                            if volatility_predictor_bg and volatility_predictor_bg.is_trained:
                                vol = volatility_predictor_bg.predict_volatility(df_analysis)
                                if vol['level'] == 'HIGH': signal['sl'] *= vol['sl_multiplier']
                                
                            if entry_timer_bg:
                                timing = entry_timer_bg.analyze_entry_timing(df_analysis, signal['direction'])
                                if not timing['should_enter']:
                                    symbol_statuses[symbol]['zone'] = f"Wait({timing['timing']})"
                                    signal = None
                            
                            if signal and mtf_analyzer_bg and config.use_mtf_filter:
                                mtf = mtf_analyzer_bg.analyze_mtf()
                                bias = mtf['overall_bias']
                                if (bias=="BULLISH" and signal['direction']=="SELL") or (bias=="BEARISH" and signal['direction']=="BUY"):
                                    if signal.get('stars',0) < 5:
                                        symbol_statuses[symbol]['zone'] = "MTF Block"
                                        signal = None
                            
                            if signal and confluence_engine:
                                conf = confluence_engine.calculate_confluence(df_analysis, signal['direction'])
                                if not conf['pass']:
                                    symbol_statuses[symbol]['zone'] = f"LowConf({conf['score']})"
                                    signal = None
                                else:
                                    signal['confluence_score'] = conf['score']
                                    last_status_message = f"Signal Found on {symbol}!"
                                    last_signal_processed = signal

                    # 4. ADD SIGNAL TO QUEUE OR EXECUTE DIRECTLY
                    if signal and can_trade_now_sym:
                        # Use entry queue if enabled
                        if config.use_entry_queue and entry_queue_manager:
                            # Add signal to queue
                            if entry_queue_manager.add_signal(signal):
                                # Resolve conflicts
                                entry_queue_manager.resolve_conflicts()
                                last_status_message = f"📥 Signal queued: {signal.get('direction')} (Q: {signal.get('quality', 0)}, P: {signal.get('priority', 99)})"
                        else:
                            # Direct execution (legacy mode)
                            # Double check cooldown
                            if last_signal_time is None or (datetime.now() - last_signal_time).seconds > config.signal_cooldown_seconds:
                                
                                # Kelly
                                base_lot = signal.get('lot_size', config.lot_size)
                                if ai_predictor_bg and hasattr(ai_predictor_bg, 'get_smart_lot_size'):
                                    try:
                                        acc = get_account_info()
                                        base_lot = ai_predictor_bg.get_smart_lot_size(acc.get('balance',1000), base_lot)
                                        signal['lot_size'] = base_lot
                                    except: pass
                                
                                # Martingale
                                if martingale_manager:
                                    mg = martingale_manager.get_next_lot(base_lot)
                                    signal['lot_size'] = mg['lot']
                                    signal['martingale_level'] = mg['level']
                                
                                if open_trade(signal):
                                    last_signal_time = datetime.now()
                                    last_signal = signal
                                    last_status_message = f"✅ Trade Opened: {signal['direction']}"
                                    # Clear the dashboard signal immediately so it returns to 'Scanning...'
                                    last_signal_processed = None
                                else:
                                    last_status_message = f"❌ Trade Failed"
                    
                    if not signal:
                        last_status_message = f"Scanning {symbol}..."

            except Exception as e:
                logger.error(f"AI Task Error: {e}")
                import traceback
                traceback.print_exc()
            finally:
                is_analyzing_ai = False


        # ==================================================================
        # INITIAL SYNCHRONOUS STARTUP
        # ==================================================================
        if COLORS_AVAILABLE:
            print(f"\n{Fore.YELLOW}⏳ Initializing System & Training AI... Please wait...{Style.RESET_ALL}")
        else:
            print("\n⏳ Initializing System & Training AI... Please wait...")

        # 1. Fetch Initial Data (Blocking)
        market_data_task()
        
        # 2. Train AI Models (Blocking) - รอให้ train เสร็จก่อน
        # This ensures AI is ready BEFORE the dashboard pops up
        print("📊 Fetching market data for training...")
        ai_task()
        
        # 3. รอให้ AI train เสร็จก่อนแสดง dashboard
        print("🧠 Waiting for AI training to complete...")
        max_wait_time = 300  # รอสูงสุด 5 นาที
        wait_start = time.time()
        
        for symbol in config.symbols:
            ai_predictor = ai_predictors.get(symbol)
            if ai_predictor and not ai_predictor.is_trained:
                # ถ้ายังไม่ train ให้รอ
                while not ai_predictor.is_trained:
                    if time.time() - wait_start > max_wait_time:
                        logger.warning(f"⚠️ Training timeout for {symbol}, proceeding anyway...")
                        break
                    
                    # ตรวจสอบว่ามีข้อมูลเพียงพอหรือไม่
                    if cached_df is not None and len(cached_df) > 2000:
                        # ลอง train อีกครั้ง
                        logger.info(f"🔄 Retrying training for {symbol}...")
                        df_deep = get_candles(symbol, config.timeframe, 12000)  # Increased to 12000 for better accuracy
                        if df_deep is not None and len(df_deep) > 2000:
                            print(f"\n{'='*60}")
                            print(f"🧠 RETRYING TRAINING FOR {symbol}")
                            print(f"{'='*60}")
                            ai_predictor.train(df_deep, epochs=20, verbose=True)
                        else:
                            # ใช้ข้อมูลที่มี
                            print(f"\n{'='*60}")
                            print(f"🧠 TRAINING FOR {symbol} (Using Available Data)")
                            print(f"{'='*60}")
                            ai_predictor.train(cached_df, epochs=20, verbose=True)
                    
                    # รอ 2 วินาทีก่อนตรวจสอบอีกครั้ง
                    time.sleep(2)
                    
                    # แสดง progress
                    elapsed = int(time.time() - wait_start)
                    if COLORS_AVAILABLE:
                        print(f"{Fore.YELLOW}⏳ Training in progress... ({elapsed}s){Style.RESET_ALL}", end='\r')
                    else:
                        print(f"⏳ Training in progress... ({elapsed}s)", end='\r')
        
        # Clear progress line
        print(" " * 50, end='\r')
        
        # ตรวจสอบผลลัพธ์
        all_trained = True
        for symbol in config.symbols:
            ai_predictor = ai_predictors.get(symbol)
            if ai_predictor and not ai_predictor.is_trained:
                all_trained = False
                logger.warning(f"⚠️ {symbol}: AI training incomplete, but proceeding...")
        
        if all_trained:
            if COLORS_AVAILABLE:
                print(f"{Fore.GREEN}✅ AI Training Complete! Starting Dashboard...{Style.RESET_ALL}\n")
            else:
                print("✅ AI Training Complete! Starting Dashboard...\n")
        else:
            if COLORS_AVAILABLE:
                print(f"{Fore.YELLOW}⚠️ Some AI models not trained, but starting dashboard anyway...{Style.RESET_ALL}\n")
            else:
                print("⚠️ Some AI models not trained, but starting dashboard anyway...\n")

        while True:
            # ==================================================================
            # 1. FAST LOOP: DASHBOARD UPDATE (Every 1s)
            # ==================================================================
            current_time = time.time()
            if current_time - last_dashboard_time >= config.dashboard_interval:
                check_count += 1
                
                try:
                    tick = mt5.symbol_info_tick(config.symbol)
                    
                    # Status text
                    if is_analyzing_ai:
                        status_extra = f"Analyzing... ({int(time.time() - last_ai_time)}s)"
                    else:
                        # If continuous, just show Scanning or Ready
                        status_extra = "Scanning..."
                    
                    # If market data hasn't updated in a while, show warning
                    data_lag = time.time() - last_market_data_time
                    if data_lag > 10:
                        status_extra += f" | ⚠️ Data Lag: {int(data_lag)}s"
                    
                    print_dashboard(
                        cached_df, last_signal_processed, 
                        cached_ai_data['direction'], cached_ai_data['conf'],
                        cached_ai_data['trained'],
                        check_count, None, ai_predictors.get(config.symbol), None,
                        status_message=f"Price: {tick.bid if tick else 0:.2f} | {status_extra}",
                        martingale_info=martingale_manager.get_status_info() if martingale_manager else None,
                        ai_timestamp=cached_ai_data.get('timestamp')
                    )
                        
                except Exception as e:
                    logger.error(f"Dashboard Update Error: {e}")
                
                last_dashboard_time = current_time

            # ==================================================================
            # 2. THREAD CONTROL
            # ==================================================================
            
            # Start Market Data Task (Frequent)
            if not is_updating_market and (current_time - last_market_data_time >= market_data_interval):
                last_market_data_time = current_time
                market_thread = threading.Thread(target=market_data_task)
                market_thread.daemon = True
                market_thread.start()
                
            # Start AI Task (Continuous - whenever previous finishes)
            # We add a small 1s buffer just to not choke CPU entirely if AI is super fast
            if not is_analyzing_ai and (current_time - last_ai_time >= 1.0): 
                last_ai_time = current_time
                ai_thread = threading.Thread(target=ai_task)
                ai_thread.daemon = True
                ai_thread.start()
            
            # Process Entry Queue
            if config.use_entry_queue and entry_queue_manager:
                queue_signal = entry_queue_manager.get_best_signal()
                if queue_signal and can_trade():
                    # Double check cooldown
                    if last_signal_time is None or (datetime.now() - last_signal_time).seconds > config.signal_cooldown_seconds:
                        # Kelly
                        base_lot = queue_signal.get('lot_size', config.lot_size)
                        current_predictor = ai_predictors.get(config.symbol)
                        if current_predictor and hasattr(current_predictor, 'get_smart_lot_size'):
                            try:
                                acc = get_account_info()
                                base_lot = current_predictor.get_smart_lot_size(acc.get('balance',1000), base_lot)
                                queue_signal['lot_size'] = base_lot
                            except: pass
                        
                        # Martingale
                        if martingale_manager:
                            mg = martingale_manager.get_next_lot(base_lot)
                            queue_signal['lot_size'] = mg['lot']
                            queue_signal['martingale_level'] = mg['level']
                        
                        if open_trade(queue_signal):
                            last_signal_time = datetime.now()
                            last_signal = queue_signal
                            last_status_message = f"✅ Trade Opened from Queue: {queue_signal['direction']}"
                            last_signal_processed = None
                        else:
                            last_status_message = f"❌ Trade Failed from Queue"
            
            time.sleep(0.1) 


            
    except KeyboardInterrupt:
        print("\n")
        logger.info("🛑 Bot stopped by user")
        
        # Show final statistics
        if trade_logger:
            win_rate, wins, losses = trade_logger.get_win_rate()
            daily_pnl = trade_logger.get_daily_pnl()
            # Get primary predictor stats
            current_predictor = ai_predictors.get(config.symbol)
            ai_acc = current_predictor.get_recent_accuracy() if current_predictor else 0
            
            if COLORS_AVAILABLE:
                print(f"\n{Fore.CYAN}{'━'*50}{Style.RESET_ALL}")
                print(f"{Fore.YELLOW}📊 FINAL STATISTICS{Style.RESET_ALL}")
                print(f"{Fore.CYAN}{'━'*50}{Style.RESET_ALL}")
                print(f"  Win Rate: {Fore.GREEN if win_rate > 50 else Fore.RED}{win_rate:.1f}%{Style.RESET_ALL} ({wins}W/{losses}L)")
                print(f"  Today P/L: {Fore.GREEN if daily_pnl >= 0 else Fore.RED}${daily_pnl:+.2f}{Style.RESET_ALL}")
                print(f"  AI Accuracy: {Fore.GREEN if ai_acc > 60 else Fore.YELLOW}{ai_acc:.1f}%{Style.RESET_ALL}")
                print(f"{Fore.CYAN}{'━'*50}{Style.RESET_ALL}\n")
            else:
                logger.info(f"📊 Final Stats:")
                logger.info(f"   Win Rate: {win_rate:.1f}% ({wins}W/{losses}L)")
                logger.info(f"   Today P/L: ${daily_pnl:+.2f}")
                logger.info(f"   AI Accuracy: {ai_acc:.1f}%")
            
    finally:
        mt5.shutdown()
        logger.info("👋 Disconnected from MT5")


# ==============================================================================
# BACKTEST MODE
# ==============================================================================

def run_backtest_mode(days: int = 30, balance: float = 10000):
    """รัน Backtest Mode"""
    print("\n" + "="*60)
    print("📊 BACKTEST MODE")
    print("="*60)
    
    # Use DEEP_LEARNING_AVAILABLE or ULTRA_AI_AVAILABLE instead of ADVANCED_AI_AVAILABLE
    if not DEEP_LEARNING_AVAILABLE and not ULTRA_AI_AVAILABLE:
        print("⚠️ Warning: AI models not available. Backtest will run with basic signal generation.")
        print("   Install tensorflow for full AI backtesting: pip install tensorflow")
    
    # Import PaperTradingEngine for backtest
    try:
        from paper_trading import PaperTradingEngine
    except ImportError:
        print("❌ PaperTradingEngine not available")
        return
    
    if not mt5.initialize():
        print("❌ MT5 initialization failed")
        return
    
    try:
        # Get historical data
        bars_needed = days * 24 * 12  # M5 bars for X days
        print(f"📥 Loading {days} days of historical data...")
        
        df = get_candles(config.symbol, config.timeframe, min(bars_needed, 10000))
        if df is None or len(df) < 500:
            print("❌ Not enough historical data")
            return
        
        print(f"✅ Loaded {len(df)} bars from {df.index[0]} to {df.index[-1]}")
        
        # Calculate indicators
        print("📈 Calculating indicators...")
        df = calculate_indicators(df)
        
        # Initialize Paper Trading Engine
        print("🚀 Running backtest with Paper Trading Engine...")
        paper_engine = PaperTradingEngine(initial_balance=balance)
        
        # Initialize AI predictor if available
        ai_predictor = None
        if DEEP_LEARNING_AVAILABLE or ULTRA_AI_AVAILABLE:
            try:
                if ULTRA_AI_AVAILABLE:
                    from ultra_ai_predictor import UltraAIPredictor
                    ai_predictor = UltraAIPredictor(lookback=config.lstm_lookback)
                elif DEEP_LEARNING_AVAILABLE:
                    ai_predictor = UltimateEnsemble(lookback=config.lstm_lookback)
            except Exception as e:
                print(f"⚠️ AI predictor initialization failed: {e}")
        
        # Simulate trading on historical data
        equity_curve = [balance]
        signal_count = 0
        
        print(f"📊 Processing {len(df)} bars...")
        for i in range(100, len(df)):
            df_slice = df.iloc[:i+1].copy()
            df_slice = calculate_indicators(df_slice)
            
            # Get AI prediction if available
            ai_direction = "NEUTRAL"
            ai_confidence = 0.0
            
            if ai_predictor and len(df_slice) >= ai_predictor.lookback:
                try:
                    pred = ai_predictor.predict(df_slice)
                    if isinstance(pred, dict):
                        ai_direction = pred.get('direction', 'NEUTRAL')
                        ai_confidence = pred.get('confidence', 0.0)
                    elif isinstance(pred, tuple):
                        ai_direction, ai_confidence = pred
                except Exception as e:
                    pass
            
            # Generate signal
            signal = generate_signals(df_slice, ai_direction, ai_confidence)
            
            if signal:
                current_price = df_slice['close'].iloc[-1]
                ticket = paper_engine.open_trade(signal, current_price)
                if ticket:
                    signal_count += 1
                    if signal_count % 10 == 0:
                        print(f"  Signal #{signal_count} at {df_slice.index[-1]}")
            
            # Update paper trades with current price
            current_price = df_slice['close'].iloc[-1]
            paper_engine.update_trades({config.symbol: current_price})
            
            # Record equity every 100 bars
            if i % 100 == 0:
                equity_curve.append(paper_engine.equity)
        
        # Final equity
        equity_curve.append(paper_engine.equity)
        
        # Print results
        print("\n" + "="*60)
        print("📊 BACKTEST RESULTS")
        print("="*60)
        print(f"Initial Balance: ${balance:.2f}")
        print(f"Final Balance: ${paper_engine.balance:.2f}")
        print(f"Final Equity: ${paper_engine.equity:.2f}")
        print(f"Total P/L: ${paper_engine.equity - balance:+.2f}")
        print(f"Return: {(paper_engine.equity - balance) / balance * 100:+.2f}%")
        print(f"Total Trades: {len(paper_engine.trades)}")
        
        if paper_engine.trades:
            wins = sum(1 for t in paper_engine.trades if t.profit > 0)
            losses = sum(1 for t in paper_engine.trades if t.profit <= 0)
            win_rate = wins / len(paper_engine.trades) * 100 if paper_engine.trades else 0
            total_profit = sum(t.profit for t in paper_engine.trades)
            avg_profit = total_profit / len(paper_engine.trades) if paper_engine.trades else 0
            print(f"Win Rate: {win_rate:.1f}% ({wins}W/{losses}L)")
            print(f"Average Profit per Trade: ${avg_profit:+.2f}")
        
        return {
            'initial_balance': balance,
            'final_balance': paper_engine.balance,
            'final_equity': paper_engine.equity,
            'total_pnl': paper_engine.equity - balance,
            'return_pct': (paper_engine.equity - balance) / balance * 100,
            'trades': len(paper_engine.trades),
            'equity_curve': equity_curve
        }
        
    finally:
        mt5.shutdown()


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "--backtest" or sys.argv[1] == "-b":
            days = int(sys.argv[2]) if len(sys.argv) > 2 else 30
            balance = float(sys.argv[3]) if len(sys.argv) > 3 else 10000
            run_backtest_mode(days=days, balance=balance)
        elif sys.argv[1] == "--help" or sys.argv[1] == "-h":
            print("""
Gold SMC AI Trading Bot v9.0 - Ultimate AI Arsenal
===================================================

Usage:
  python gold_smc_ai_bot.py              # Run live trading
  python gold_smc_ai_bot.py --backtest   # Run backtest (30 days)
  python gold_smc_ai_bot.py -b 60        # Backtest 60 days
  python gold_smc_ai_bot.py -b 30 10000  # Backtest 30 days, $10000 balance
  
Options:
  --backtest, -b  Run backtest mode
  --help, -h      Show this help
            """)
        else:
            print(f"Unknown option: {sys.argv[1]}")
            print("Use --help for usage information")
    else:
        run_bot()
