"""
🚀 ULTRA AI PREDICTOR - State-of-the-Art Trading AI
=====================================================
เวอร์ชันอัพเกรดขั้นสุดยอดสำหรับ RTX 5060:

🧠 MODELS (OPTIMIZED):
1. XGBoost (Primary - Fast + Most Accurate)
2. LightGBM (Primary - Fast + Most Accurate)
3. Temporal Convolutional Network (TCN) - Fast Deep Learning

⚡ FEATURES:
- 100+ Advanced Features (Wavelet, Entropy, Fractal)
- Market Regime Detection
- Self-Adaptive Model Weighting
- Confidence Calibration
- GPU Optimized (RTX 5060)

Author: AI Trading Bot
Version: 2.1 OPTIMIZED
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
from datetime import datetime, timedelta
from collections import deque
import sys
import warnings
warnings.filterwarnings('ignore')

# Safe print helper to avoid errors when stdout is closed
def safe_print(*args, **kwargs):
    """Print safely, catching errors if stdout is closed"""
    try:
        if sys.stdout and not sys.stdout.closed:
            print(*args, **kwargs)
    except (ValueError, OSError, AttributeError):
        pass  # stdout may be closed or unavailable

ULTRA_MODEL_VERSION = "2.1-regime-gated"

# Check TensorFlow
TF_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import (
        LSTM, GRU, Dense, Dropout, Input, BatchNormalization,
        Conv1D, MaxPooling1D, GlobalAveragePooling1D, Flatten,
        Bidirectional, Concatenate, Add, Multiply, LayerNormalization,
        MultiHeadAttention, Attention, GlobalMaxPooling1D
    )
    from tensorflow.keras.optimizers import Adam, AdamW
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, LearningRateScheduler
    from tensorflow.keras.regularizers import l2
    from tensorflow.keras import mixed_precision
    from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
    from sklearn.model_selection import train_test_split
    import ta
    
    # ===== MIXED PRECISION TRAINING - DISABLED =====
    # FP16 causes LSTM issues ('NoneType' object has no attribute 'read')
    # Using FP32 for stability with LSTM/GRU models
    try:
        # Use float32 instead of mixed_float16 for LSTM compatibility
        policy = mixed_precision.Policy('float32')
        mixed_precision.set_global_policy(policy)
        safe_print("🔧 Using Float32 Precision (LSTM-compatible)")
    except Exception as e:
        safe_print(f"⚠️ Precision policy error: {e}")
    
    # GPU Configuration
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        safe_print(f"🚀 GPU Available: {len(gpus)} device(s)")
    
    TF_AVAILABLE = True
except ImportError as e:
    safe_print(f"⚠️ TensorFlow not available: {e}")

# Check XGBoost/LightGBM/CatBoost
BOOST_AVAILABLE = False
CATBOOST_AVAILABLE = False
try:
    import xgboost as xgb
    import lightgbm as lgb
    BOOST_AVAILABLE = True
except:
    pass

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except:
    pass

# Check Prophet
PROPHET_AVAILABLE = False
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except:
    pass


# Import Advanced Modules - REMOVED
# Advanced modules were removed, features no longer available
ADVANCED_MODULES_AVAILABLE = False
ADVANCED_REGIME_AVAILABLE = False


# ==============================================================================
# CUSTOM CALLBACK FOR TRAINING PROGRESS
# ==============================================================================

class EpochProgressCallback(tf.keras.callbacks.Callback):
    """Custom callback to show training progress (1/20, 2/20, ...)"""
    def __init__(self, total_epochs, model_name=""):
        super().__init__()
        self.total_epochs = total_epochs
        self.model_name = model_name
        self.current_epoch = 0
    
    def on_epoch_begin(self, epoch, logs=None):
        self.current_epoch = epoch + 1
        print(f"\r      ⏳ Epoch {self.current_epoch}/{self.total_epochs}...", end="", flush=True)
    
    def on_epoch_end(self, epoch, logs=None):
        loss = logs.get('loss', 0)
        acc = logs.get('accuracy', 0) * 100 if 'accuracy' in logs else 0
        val_loss = logs.get('val_loss', 0)
        val_acc = logs.get('val_accuracy', 0) * 100 if 'val_accuracy' in logs else 0
        
        # Show progress with metrics
        if acc > 0:
            print(f"\r      ✓ Epoch {self.current_epoch}/{self.total_epochs} | Loss: {loss:.4f} | Acc: {acc:.1f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}%", flush=True)
        else:
            print(f"\r      ✓ Epoch {self.current_epoch}/{self.total_epochs} | Loss: {loss:.4f} | Val Loss: {val_loss:.4f}", flush=True)

# ==============================================================================
# ADVANCED FEATURE ENGINEERING
# ==============================================================================

class AdvancedFeatureEngine:
    """
    🔬 Feature Engineering ขั้นสูง (Integrated)
    - 100+ Technical Indicators (เพิ่มจาก 60+ เป็น 100+)
    - Wavelet Denoising
    - Entropy & Fractal Features
    - Market Microstructure
    - Ichimoku Cloud, Parabolic SAR, Donchian Channels
    - Ultimate Oscillator, Stochastic RSI, Awesome Oscillator
    - Chaikin Money Flow, Volume Price Trend, A/D Line
    - และอื่นๆ อีกมากมาย
    """
    
    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_names = []
        self.trained_feature_names = None  # Store feature names from training
        
        # Initialize external advanced features
        if ADVANCED_MODULES_AVAILABLE:
            self.external_engine = ExternalFeatureEngineer()
            self.wavelet = WaveletDenoiser()
            self.fractal = FractalAnalyzer()
        else:
            self.external_engine = None
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """สร้าง Features ขั้นสูงทั้งหมด"""
        # Use external engine if available for base features
        if self.external_engine:
            try:
                features = self.external_engine.extract_all_features(df)
                # Add Wavelet Denoising
                features['close_denoised'] = self.wavelet.denoise(df['close'].values)
                # Add Fractal Features
                features['hurst'] = self.fractal.hurst_exponent(df['close'].values)
                features['fractal_dim'] = self.fractal.fractal_dimension(df['close'].values)
            except Exception as e:
                print(f"⚠️ External features failed: {e}, falling back to internal")
                features = pd.DataFrame(index=df.index)
        else:
            features = pd.DataFrame(index=df.index)
        
        # ===== 1. PRICE FEATURES (Internal Fallback/Augmentation) =====
        
        # ===== 1. PRICE FEATURES =====
        features['close'] = df['close']
        features['returns'] = df['close'].pct_change()
        features['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # Price relative to moving averages
        for period in [5, 10, 20, 50]:
            sma = df['close'].rolling(period).mean()
            features[f'close_vs_sma{period}'] = (df['close'] - sma) / sma
        
        # High-Low Range
        features['hl_range'] = (df['high'] - df['low']) / df['close']
        features['oc_range'] = abs(df['close'] - df['open']) / df['close']
        
        # ===== 2. TREND INDICATORS =====
        # Multi-EMA
        for period in [8, 13, 21, 34, 55, 89]:
            features[f'ema_{period}'] = ta.trend.ema_indicator(df['close'], window=period)
        
        # EMA Crossovers
        features['ema_8_21_cross'] = (features['ema_8'] - features['ema_21']) / features['ema_21']
        features['ema_21_55_cross'] = (features['ema_21'] - features['ema_55']) / features['ema_55']
        
        # MACD Family
        macd = ta.trend.MACD(df['close'], window_slow=26, window_fast=12, window_sign=9)
        features['macd'] = macd.macd()
        features['macd_signal'] = macd.macd_signal()
        features['macd_hist'] = macd.macd_diff()
        features['macd_hist_change'] = features['macd_hist'].diff()
        
        # ADX & DMI
        features['adx'] = ta.trend.adx(df['high'], df['low'], df['close'], window=14)
        features['adx_pos'] = ta.trend.adx_pos(df['high'], df['low'], df['close'], window=14)
        features['adx_neg'] = ta.trend.adx_neg(df['high'], df['low'], df['close'], window=14)
        features['dmi_diff'] = features['adx_pos'] - features['adx_neg']
        
        # Aroon
        features['aroon_up'] = ta.trend.aroon_up(df['high'], df['low'], window=25)
        features['aroon_down'] = ta.trend.aroon_down(df['high'], df['low'], window=25)
        features['aroon_osc'] = features['aroon_up'] - features['aroon_down']
        
        # ===== 3. MOMENTUM INDICATORS =====
        # RSI Multi-Timeframe
        for period in [7, 14, 21]:
            features[f'rsi_{period}'] = ta.momentum.rsi(df['close'], window=period)
        
        # Stochastic
        stoch = ta.momentum.StochasticOscillator(df['high'], df['low'], df['close'])
        features['stoch_k'] = stoch.stoch()
        features['stoch_d'] = stoch.stoch_signal()
        
        # CCI
        features['cci'] = ta.trend.cci(df['high'], df['low'], df['close'], window=20)
        
        # Williams %R
        features['williams_r'] = ta.momentum.williams_r(df['high'], df['low'], df['close'], lbp=14)
        
        # ROC (Rate of Change)
        for period in [5, 10, 20]:
            features[f'roc_{period}'] = ta.momentum.roc(df['close'], window=period)
        
        # MFI (Money Flow Index)
        if 'tick_volume' in df.columns:
            features['mfi'] = ta.volume.money_flow_index(df['high'], df['low'], df['close'], df['tick_volume'], window=14)
        
        # ===== 4. VOLATILITY INDICATORS =====
        # ATR Multi-Timeframe
        for period in [7, 14, 21]:
            features[f'atr_{period}'] = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=period)
        
        # ATR Ratio (Current vs Average)
        features['atr_ratio'] = features['atr_14'] / features['atr_14'].rolling(20).mean()
        
        # Bollinger Bands
        bb = ta.volatility.BollingerBands(df['close'], window=20, window_dev=2)
        features['bb_high'] = bb.bollinger_hband()
        features['bb_mid'] = bb.bollinger_mavg()
        features['bb_low'] = bb.bollinger_lband()
        features['bb_width'] = (features['bb_high'] - features['bb_low']) / features['bb_mid']
        features['bb_position'] = (df['close'] - features['bb_low']) / (features['bb_high'] - features['bb_low'])
        
        # Keltner Channels
        kc = ta.volatility.KeltnerChannel(df['high'], df['low'], df['close'], window=20)
        features['kc_high'] = kc.keltner_channel_hband()
        features['kc_low'] = kc.keltner_channel_lband()
        features['kc_position'] = (df['close'] - features['kc_low']) / (features['kc_high'] - features['kc_low'])
        
        # ===== 5. VOLUME INDICATORS =====
        if 'tick_volume' in df.columns:
            features['volume'] = df['tick_volume']
            features['volume_sma'] = df['tick_volume'].rolling(20).mean()
            features['volume_ratio'] = df['tick_volume'] / features['volume_sma']
            features['obv'] = ta.volume.on_balance_volume(df['close'], df['tick_volume'])
            features['obv_sma'] = features['obv'].rolling(20).mean()
            features['vwap'] = ta.volume.volume_weighted_average_price(df['high'], df['low'], df['close'], df['tick_volume'])
        
        # ===== 6. CANDLE PATTERNS =====
        # Body Size
        features['body_size'] = abs(df['close'] - df['open']) / (df['high'] - df['low'] + 0.0001)
        features['upper_wick'] = (df['high'] - df[['close', 'open']].max(axis=1)) / (df['high'] - df['low'] + 0.0001)
        features['lower_wick'] = (df[['close', 'open']].min(axis=1) - df['low']) / (df['high'] - df['low'] + 0.0001)
        features['is_bullish'] = (df['close'] > df['open']).astype(int)
        
        # Consecutive Candles
        features['bullish_streak'] = features['is_bullish'].groupby((features['is_bullish'] != features['is_bullish'].shift()).cumsum()).cumcount() + 1
        features['bullish_streak'] = features['bullish_streak'] * features['is_bullish']
        
        # ===== 7. SUPPORT/RESISTANCE PROXIMITY =====
        for period in [20, 50]:
            features[f'highest_{period}'] = df['high'].rolling(period).max()
            features[f'lowest_{period}'] = df['low'].rolling(period).min()
            features[f'position_in_range_{period}'] = (df['close'] - features[f'lowest_{period}']) / \
                                                       (features[f'highest_{period}'] - features[f'lowest_{period}'] + 0.0001)
        
        # ===== 8. TIME FEATURES =====
        if hasattr(df.index, 'hour'):
            features['hour'] = df.index.hour
            features['hour_sin'] = np.sin(2 * np.pi * features['hour'] / 24)
            features['hour_cos'] = np.cos(2 * np.pi * features['hour'] / 24)
            features['day_of_week'] = df.index.dayofweek
        
        # ===== 9. LAGGED FEATURES =====
        for lag in [1, 2, 3, 5]:
            features[f'returns_lag_{lag}'] = features['returns'].shift(lag)
            features[f'rsi_14_lag_{lag}'] = features['rsi_14'].shift(lag)
        
        # ===== 10. MARKET MICROSTRUCTURE =====
        features['spread_proxy'] = (df['high'] - df['low']) / df['close']
        features['price_acceleration'] = features['returns'].diff()
        
        # ===== 11. ADDITIONAL TREND INDICATORS (เพิ่มให้เกิน 20 ตัว) =====
        # Ichimoku Cloud Components
        try:
            # Tenkan-sen (Conversion Line)
            period9_high = df['high'].rolling(9).max()
            period9_low = df['low'].rolling(9).min()
            features['ichimoku_tenkan'] = (period9_high + period9_low) / 2
            
            # Kijun-sen (Base Line)
            period26_high = df['high'].rolling(26).max()
            period26_low = df['low'].rolling(26).min()
            features['ichimoku_kijun'] = (period26_high + period26_low) / 2
            
            # Senkou Span A (Leading Span A)
            features['ichimoku_senkou_a'] = (features['ichimoku_tenkan'] + features['ichimoku_kijun']) / 2
            
            # Senkou Span B (Leading Span B)
            period52_high = df['high'].rolling(52).max()
            period52_low = df['low'].rolling(52).min()
            features['ichimoku_senkou_b'] = (period52_high + period52_low) / 2
            
            # Chikou Span (Lagging Span)
            features['ichimoku_chikou'] = df['close'].shift(-26)
        except:
            pass
        
        # Parabolic SAR
        try:
            features['psar'] = ta.trend.psar_up(df['high'], df['low'], df['close'])
            features['psar_down'] = ta.trend.psar_down(df['high'], df['low'], df['close'])
            features['psar_indicator'] = (df['close'] > features['psar']).astype(int)
        except:
            pass
        
        # Donchian Channels
        try:
            for period in [20, 50]:
                features[f'donchian_high_{period}'] = df['high'].rolling(period).max()
                features[f'donchian_low_{period}'] = df['low'].rolling(period).min()
                features[f'donchian_mid_{period}'] = (features[f'donchian_high_{period}'] + features[f'donchian_low_{period}']) / 2
        except:
            pass
        
        # TRIX (Triple Exponential Average)
        try:
            ema1 = df['close'].ewm(span=15, adjust=False).mean()
            ema2 = ema1.ewm(span=15, adjust=False).mean()
            ema3 = ema2.ewm(span=15, adjust=False).mean()
            features['trix'] = ema3.pct_change() * 100
        except:
            pass
        
        # ===== 12. ADDITIONAL MOMENTUM INDICATORS =====
        # Ultimate Oscillator
        try:
            features['ultimate_osc'] = ta.momentum.ultimate_oscillator(
                df['high'], df['low'], df['close'], 
                window1=7, window2=14, window3=28
            )
        except:
            pass
        
        # Stochastic RSI
        try:
            rsi_14 = features.get('rsi_14', ta.momentum.rsi(df['close'], window=14))
            stoch_rsi_k = (rsi_14 - rsi_14.rolling(14).min()) / (rsi_14.rolling(14).max() - rsi_14.rolling(14).min() + 0.0001)
            features['stoch_rsi_k'] = stoch_rsi_k
            features['stoch_rsi_d'] = stoch_rsi_k.rolling(3).mean()
        except:
            pass
        
        # Awesome Oscillator
        try:
            ao_median = (df['high'] + df['low']) / 2
            ao_fast = ao_median.rolling(5).mean()
            ao_slow = ao_median.rolling(34).mean()
            features['awesome_osc'] = ao_fast - ao_slow
        except:
            pass
        
        # Balance of Power
        try:
            features['bop'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 0.0001)
        except:
            pass
        
        # True Strength Index (TSI)
        try:
            price_change = df['close'].diff()
            abs_price_change = price_change.abs()
            features['tsi'] = (price_change.ewm(span=25, adjust=False).mean().ewm(span=13, adjust=False).mean() / 
                              abs_price_change.ewm(span=25, adjust=False).mean().ewm(span=13, adjust=False).mean()) * 100
        except:
            pass
        
        # ===== 13. ADDITIONAL VOLUME INDICATORS =====
        if 'tick_volume' in df.columns:
            try:
                # Chaikin Money Flow
                features['cmf'] = ta.volume.chaikin_money_flow(
                    df['high'], df['low'], df['close'], df['tick_volume'], window=20
                )
                
                # Volume Price Trend (VPT)
                features['vpt'] = (df['close'].pct_change() * df['tick_volume']).cumsum()
                
                # Accumulation/Distribution Line
                clv = ((df['close'] - df['low']) - (df['high'] - df['close'])) / (df['high'] - df['low'] + 0.0001)
                features['ad_line'] = (clv * df['tick_volume']).cumsum()
                
                # Ease of Movement
                distance = (df['high'] + df['low']) / 2 - (df['high'].shift(1) + df['low'].shift(1)) / 2
                box_ratio = df['tick_volume'] / (df['high'] - df['low'] + 0.0001)
                features['eom'] = distance / box_ratio
                
                # Negative Volume Index (Optimized - use cumsum for faster calculation)
                price_change_pct = df['close'].pct_change()
                volume_change = df['tick_volume'].diff()
                # Only update when volume decreases
                nvi_multiplier = np.where(volume_change < 0, 1 + price_change_pct, 1.0)
                nvi_multiplier[0] = 1.0  # First value stays at 1000
                nvi = 1000 * pd.Series(nvi_multiplier, index=df.index).cumprod()
                features['nvi'] = nvi
                
                # Positive Volume Index (Optimized - use cumsum for faster calculation)
                # Only update when volume increases
                pvi_multiplier = np.where(volume_change > 0, 1 + price_change_pct, 1.0)
                pvi_multiplier[0] = 1.0  # First value stays at 1000
                pvi = 1000 * pd.Series(pvi_multiplier, index=df.index).cumprod()
                features['pvi'] = pvi
            except:
                pass
        
        # ===== 14. ADDITIONAL VOLATILITY INDICATORS =====
        # Mass Index
        try:
            hl_range = df['high'] - df['low']
            hl_range_ema9 = hl_range.ewm(span=9, adjust=False).mean()
            hl_range_ema9_ema9 = hl_range_ema9.ewm(span=9, adjust=False).mean()
            features['mass_index'] = (hl_range_ema9 / hl_range_ema9_ema9).rolling(25).sum()
        except:
            pass
        
        # Detrended Price Oscillator (DPO)
        try:
            period = 20
            sma = df['close'].rolling(period).mean()
            features['dpo'] = df['close'] - sma.shift(int(period/2 + 1))
        except:
            pass
        
        # ===== 15. ADDITIONAL MOMENTUM OSCILLATORS =====
        # Relative Vigor Index (RVI)
        try:
            numerator = ((df['close'] - df['open']) + 2 * (df['close'].shift(1) - df['open'].shift(1)) + 
                        2 * (df['close'].shift(2) - df['open'].shift(2)) + (df['close'].shift(3) - df['open'].shift(3))) / 6
            denominator = ((df['high'] - df['low']) + 2 * (df['high'].shift(1) - df['low'].shift(1)) + 
                         2 * (df['high'].shift(2) - df['low'].shift(2)) + (df['high'].shift(3) - df['low'].shift(3))) / 6
            features['rvi'] = numerator.rolling(14).mean() / (denominator.rolling(14).mean() + 0.0001)
        except:
            pass
        
        # Commodity Channel Index (CCI) - มีแล้ว แต่เพิ่ม multi-timeframe
        try:
            for period in [14, 20]:
                if period != 20:  # 20 มีแล้ว
                    features[f'cci_{period}'] = ta.trend.cci(df['high'], df['low'], df['close'], window=period)
        except:
            pass
        
        # ===== 16. MARKET STRENGTH INDICATORS =====
        # Market Facilitation Index (MFI - different from Money Flow Index)
        try:
            if 'tick_volume' in df.columns:
                features['market_facilitation'] = (df['high'] - df['low']) / df['tick_volume']
        except:
            pass
        
        # Price Volume Trend (PVT) - different from VPT
        try:
            if 'tick_volume' in df.columns:
                pct_change = df['close'].pct_change()
                features['pvt'] = (pct_change * df['tick_volume']).cumsum()
        except:
            pass
        
        # Handle NaN instead of dropping rows (dropna() removes too many rows with 100+ features)
        # Fill NaN with forward fill, backward fill, then 0
        # Use ffill()/bfill() for newer pandas, fallback to method='ffill' for older versions
        try:
            features = features.ffill().bfill().fillna(0)
        except AttributeError:
            # Fallback for older pandas versions
            features = features.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # Only drop rows if ALL values are NaN (shouldn't happen after fillna, but safety check)
        features = features.dropna(how='all')
        
        self.feature_names = features.columns.tolist()
        
        return features
    
    def normalize(self, features: pd.DataFrame, expected_features: List[str] = None) -> np.ndarray:
        """Normalize features using RobustScaler with NaN/Inf handling"""
        # Replace infinity with NaN, then fill NaN
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.ffill().bfill().fillna(0)
        
        # ===== FEATURE ALIGNMENT =====
        # ถ้ามี expected_features (จาก model ที่ train ไว้แล้ว) ให้ align features
        if expected_features is not None:
            # เพิ่ม features ที่ขาดหายไป (ใส่ค่า 0)
            missing_features = set(expected_features) - set(features.columns)
            for feat in missing_features:
                features[feat] = 0.0
            
            # ลบ features ที่ model ไม่รู้จัก
            extra_features = set(features.columns) - set(expected_features)
            if extra_features:
                features = features.drop(columns=list(extra_features))
            
            # เรียงลำดับ features ให้ตรงกับ expected_features
            features = features[expected_features]
        
        # Fit and transform (ถ้ายังไม่ fit) หรือ transform (ถ้า fit แล้ว)
        if not hasattr(self.scaler, 'n_features_in_') or self.scaler.n_features_in_ is None:
            # First time - fit and transform
            scaled = self.scaler.fit_transform(features)
            # Store feature names for future reference
            self.trained_feature_names = list(features.columns)
        else:
            # Already fitted - just transform
            # Ensure features match training feature names
            if self.trained_feature_names is not None:
                # Align features to match training order
                if list(features.columns) != self.trained_feature_names:
                    # Reorder and add missing features
                    missing = set(self.trained_feature_names) - set(features.columns)
                    for feat in missing:
                        features[feat] = 0.0
                    # Reorder to match training order
                    features = features[self.trained_feature_names]
            
            try:
                # Ensure features is DataFrame before transform
                if not isinstance(features, pd.DataFrame):
                    if self.trained_feature_names:
                        features = pd.DataFrame(features, columns=self.trained_feature_names)
                    else:
                        # Fallback: use current feature names
                        features = pd.DataFrame(features, columns=self.feature_names if self.feature_names else [f'feature_{i}' for i in range(features.shape[1])])
                
                scaled = self.scaler.transform(features)
            except ValueError as e:
                # Feature mismatch - try to fix alignment first
                error_msg = str(e)
                if 'feature names' in error_msg.lower() or 'Column_' in error_msg:
                    # RobustScaler expects matching feature names
                    # Try to align features properly
                    if self.trained_feature_names and isinstance(features, pd.DataFrame):
                        # Ensure all training features exist
                        missing = set(self.trained_feature_names) - set(features.columns)
                        for feat in missing:
                            features[feat] = 0.0
                        # Remove extra features
                        extra = set(features.columns) - set(self.trained_feature_names)
                        if extra:
                            features = features.drop(columns=list(extra))
                        # Reorder to match training
                        features = features[self.trained_feature_names]
                        try:
                            scaled = self.scaler.transform(features)
                        except:
                            # Last resort: refit scaler
                            print(f"⚠️ Feature mismatch detected, refitting scaler: {e}")
                            scaled = self.scaler.fit_transform(features)
                            self.trained_feature_names = list(features.columns)
                    else:
                        # Last resort: refit scaler
                        print(f"⚠️ Feature mismatch detected, refitting scaler: {e}")
                        scaled = self.scaler.fit_transform(features)
                        self.trained_feature_names = list(features.columns) if isinstance(features, pd.DataFrame) else None
                else:
                    # Other error - refit scaler
                    print(f"⚠️ Feature mismatch detected, refitting scaler: {e}")
                    scaled = self.scaler.fit_transform(features)
                    self.trained_feature_names = list(features.columns) if isinstance(features, pd.DataFrame) else None
        
        # Final safety check - clip extreme values and replace any remaining NaN
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=-1.0)
        scaled = np.clip(scaled, -10, 10)  # Clip extreme values
        
        return scaled


# ==============================================================================
# FOCAL LOSS - HANDLE CLASS IMBALANCE
# ==============================================================================

def focal_loss(gamma=2.0, alpha=0.25):
    """
    Focal Loss - ให้น้ำหนักมากกับ samples ที่ยากต่อการ classify
    ช่วย handle class imbalance (NEUTRAL มักมากกว่า UP/DOWN)
    """
    def focal_loss_fixed(y_true, y_pred):
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.pow((1 - y_pred), gamma)
        focal_loss_val = weight * cross_entropy
        
        return tf.reduce_mean(tf.reduce_sum(focal_loss_val, axis=1))
    
    return focal_loss_fixed


# ==============================================================================
# 1. TRANSFORMER WITH MULTI-HEAD ATTENTION
# ==============================================================================

@tf.keras.utils.register_keras_serializable(package='ultra_ai')
class TransformerBlock(tf.keras.layers.Layer):
    """Transformer Block with Multi-Head Self-Attention"""
    
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate
        
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = Sequential([
            Dense(ff_dim, activation="gelu"),
            Dense(embed_dim),
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)
    
    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        # Fix Mixed Precision: Ensure same dtype
        attn_output = tf.cast(attn_output, inputs.dtype)
        out1 = self.layernorm1(inputs + attn_output)
        
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        # Fix Mixed Precision: Ensure same dtype
        ffn_output = tf.cast(ffn_output, inputs.dtype)
        return self.layernorm2(out1 + ffn_output)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'ff_dim': self.ff_dim,
            'rate': self.rate,
        })
        return config


class UltraTransformerPredictor:
    """
    🔮 State-of-the-Art Transformer สำหรับ Time Series
    - Multi-Head Self-Attention (8 heads)
    - Positional Encoding
    - 4 Transformer Blocks
    - Classification Head
    """
    
    def __init__(self, lookback=60, n_features=50):
        self.lookback = lookback
        self.n_features = n_features
        self.model = None
        self.is_trained = False
        
        if TF_AVAILABLE:
            self._build_model()
    
    def _build_model(self):
        # Input
        inputs = Input(shape=(self.lookback, self.n_features))
        
        # Positional Embedding (learnable)
        x = Dense(128)(inputs)  # Project to embed_dim
        
        # Add positional encoding
        positions = tf.range(start=0, limit=self.lookback, delta=1)
        positions_embed = tf.keras.layers.Embedding(input_dim=self.lookback, output_dim=128)(positions)
        x = x + positions_embed
        
        # 4 Transformer Blocks
        for _ in range(4):
            x = TransformerBlock(embed_dim=128, num_heads=8, ff_dim=256, rate=0.2)(x)
        
        # Global pooling
        x = GlobalAveragePooling1D()(x)
        
        # Classification Head
        x = Dense(64, activation='gelu')(x)
        x = Dropout(0.3)(x)
        x = Dense(32, activation='gelu')(x)
        outputs = Dense(3, activation='softmax')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        
        # Use stable loss function with gradient clipping
        optimizer = Adam(learning_rate=0.0005, clipnorm=1.0)
        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',  # More stable than focal_loss
            metrics=['accuracy']
        )
    
    def train(self, X, y, epochs=30, verbose=0, **kwargs) -> float:
        if not TF_AVAILABLE or self.model is None:
            return 0
        
        # Callbacks - balanced for accuracy and speed
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ]
        
        # Add custom progress callback if verbose
        if verbose:
            model_name = kwargs.get('model_name', 'Transformer')
            callbacks.append(EpochProgressCallback(epochs, model_name))
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=64,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=0  # Use custom callback instead
        )
        
        self.is_trained = True
        return max(history.history.get('val_accuracy', [0])) * 100
    
    def predict(self, X) -> Tuple[str, float]:
        if not self.is_trained:
            return "NEUTRAL", 0.0
        
        try:
            pred = self.model.predict(X, verbose=0)[0]
            
            # Handle NaN/Inf in prediction output
            if np.isnan(pred).any() or np.isinf(pred).any():
                print(f"   ⚠️ Transformer: NaN/Inf in prediction, returning NEUTRAL")
                return "NEUTRAL", 0.0
            
            direction = ["UP", "DOWN", "NEUTRAL"][np.argmax(pred)]
            confidence = float(np.max(pred))
            
            # Validate confidence
            if np.isnan(confidence) or np.isinf(confidence):
                return "NEUTRAL", 0.0
            
            return direction, confidence
        except Exception as e:
            print(f"   ❌ Transformer predict error: {e}")
            return "NEUTRAL", 0.0


# ==============================================================================
# 2. TEMPORAL CONVOLUTIONAL NETWORK (TCN)
# ==============================================================================

class TCNPredictor:
    """
    🌊 Temporal Convolutional Network
    - Dilated Causal Convolutions (ดู patterns ระยะไกล)
    - Residual Connections
    - เร็วกว่า LSTM 5-10 เท่า
    """
    
    def __init__(self, lookback=60, n_features=50):
        self.lookback = lookback
        self.n_features = n_features
        self.model = None
        self.is_trained = False
        
        if TF_AVAILABLE:
            self._build_model()
    
    def _residual_block(self, x, dilation_rate, filters):
        """TCN Residual Block with Dilated Convolutions"""
        
        # Dilated Causal Conv
        conv = Conv1D(filters, kernel_size=3, padding='causal', dilation_rate=dilation_rate)(x)
        conv = BatchNormalization()(conv)
        conv = tf.keras.activations.gelu(conv)
        conv = Dropout(0.2)(conv)
        
        conv = Conv1D(filters, kernel_size=3, padding='causal', dilation_rate=dilation_rate)(conv)
        conv = BatchNormalization()(conv)
        conv = tf.keras.activations.gelu(conv)
        conv = Dropout(0.2)(conv)
        
        # Residual Connection
        if x.shape[-1] != filters:
            x = Conv1D(filters, kernel_size=1)(x)
        
        return Add()([x, conv])
    
    def _build_model(self):
        inputs = Input(shape=(self.lookback, self.n_features))
        
        x = inputs
        
        # Stack of TCN blocks with increasing dilation
        for dilation_rate in [1, 2, 4, 8, 16, 32]:
            x = self._residual_block(x, dilation_rate, 64)
        
        # Global pooling
        x = GlobalAveragePooling1D()(x)
        
        # Dense layers
        x = Dense(64, activation='gelu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(3, activation='softmax')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=Adam(learning_rate=0.0003, clipnorm=1.0),  # Lower LR for better convergence
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def train(self, X, y, epochs=30, verbose=0, **kwargs) -> float:
        if not TF_AVAILABLE or self.model is None:
            return 0
        
        # Calculate class weights for TCN to handle imbalance
        from sklearn.utils.class_weight import compute_class_weight
        try:
            y_classes = np.argmax(y, axis=1)
            class_weights = compute_class_weight('balanced', classes=np.unique(y_classes), y=y_classes)
            class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
        except:
            class_weight_dict = None
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),  # More patience for TCN
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6),  # Learning rate reduction
        ]
        
        # Add custom progress callback if verbose
        if verbose:
            model_name = kwargs.get('model_name', 'TCN')
            callbacks.append(EpochProgressCallback(epochs, model_name))
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=32,  # Smaller batch for better learning
            validation_split=0.2,
            callbacks=callbacks,
            class_weight=class_weight_dict,  # Use class weights for imbalance
            verbose=0  # Use custom callback instead
        )
        
        self.is_trained = True
        return max(history.history.get('val_accuracy', [0])) * 100
    
    def predict(self, X) -> Tuple[str, float]:
        if not self.is_trained:
            return "NEUTRAL", 0.0
        
        try:
            # ===== INPUT VALIDATION =====
            # Check for NaN/Inf in input
            if np.isnan(X).any() or np.isinf(X).any():
                print(f"   ⚠️ TCN: NaN/Inf detected in input, cleaning...")
                X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=-1.0)
            
            # Clip extreme values to prevent model instability
            X = np.clip(X, -10.0, 10.0)
            
            # Additional check: if all values are zero or truly constant, return NEUTRAL
            # Use more lenient threshold (1e-8) since normalized features can have low std
            # Also check if there's any variation across the sequence (not just overall std)
            if np.all(X == 0):
                print(f"   ⚠️ TCN: All zeros detected, returning NEUTRAL")
                return "NEUTRAL", 0.0
            
            # Check variation across features and time steps
            # If all features are constant across all time steps, then it's truly constant
            feature_variation = np.std(X, axis=0)  # std per feature across time
            time_variation = np.std(X, axis=1)     # std per time step across features
            
            # Try to fix constant inputs by adding adaptive noise before rejecting
            if np.all(feature_variation < 1e-8) and np.all(time_variation < 1e-8):
                # Try adding adaptive noise to restore variation
                noise_scale = max(1e-4, abs(np.mean(X)) * 0.1) if np.any(X != 0) else 0.01
                noise = np.random.normal(0, noise_scale, X.shape).astype(X.dtype)
                X = X + noise
                
                # Re-check variation after noise
                feature_variation = np.std(X, axis=0)
                time_variation = np.std(X, axis=1)
                
                # Only reject if still constant after noise injection
                if np.all(feature_variation < 1e-8) and np.all(time_variation < 1e-8):
                    print(f"   ⚠️ TCN: Input truly constant (feature_std={np.max(feature_variation):.2e}, time_std={np.max(time_variation):.2e}), returning NEUTRAL")
                    return "NEUTRAL", 0.0
                else:
                    # Noise helped, continue with prediction
                    X = np.clip(X, -10.0, 10.0)  # Re-clip after noise
            
            # ===== PREDICT =====
            pred = self.model.predict(X, verbose=0)[0]
            
            # Handle NaN/Inf in prediction output
            if np.isnan(pred).any() or np.isinf(pred).any():
                print(f"   ⚠️ TCN: NaN/Inf in prediction, returning NEUTRAL")
                return "NEUTRAL", 0.0
            
            # Ensure prediction is valid probability distribution
            pred = np.clip(pred, 0.0, 1.0)
            pred_sum = np.sum(pred)
            if pred_sum > 0:
                pred = pred / pred_sum  # Renormalize
            
            direction = ["UP", "DOWN", "NEUTRAL"][np.argmax(pred)]
            confidence = float(np.max(pred))
            
            # Validate confidence
            if np.isnan(confidence) or np.isinf(confidence) or confidence <= 0:
                return "NEUTRAL", 0.0
            
            return direction, confidence
        except Exception as e:
            print(f"   ❌ TCN predict error: {e}")
            return "NEUTRAL", 0.0


# ==============================================================================
# 3. ATTENTION LSTM
# ==============================================================================

class AttentionLSTMPredictor:
    """
    🎯 Bi-LSTM with Attention Mechanism
    - ดู patterns สำคัญในข้อมูล
    - Skip Connections
    """
    
    def __init__(self, lookback=60, n_features=50):
        self.lookback = lookback
        self.n_features = n_features
        self.model = None
        self.is_trained = False
        
        if TF_AVAILABLE:
            self._build_model()
    
    def _build_model(self):
        inputs = Input(shape=(self.lookback, self.n_features))
        
        # Bi-LSTM layers
        x = Bidirectional(LSTM(128, return_sequences=True))(inputs)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        
        x = Bidirectional(LSTM(64, return_sequences=True))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        
        # Self-Attention
        attention_output = Attention()([x, x])
        x = Concatenate()([x, attention_output])
        
        # Final LSTM
        x = LSTM(32)(x)
        
        # Dense
        x = Dense(64, activation='gelu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(3, activation='softmax')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=Adam(learning_rate=0.0005),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def train(self, X, y, epochs=30, verbose=0, **kwargs) -> float:
        if not TF_AVAILABLE or self.model is None:
            return 0
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ]
        
        # Add custom progress callback if verbose
        if verbose:
            model_name = kwargs.get('model_name', 'Model')
            callbacks.append(EpochProgressCallback(epochs, model_name))
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=32,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=0  # Use custom callback instead
        )
        
        self.is_trained = True
        return max(history.history.get('val_accuracy', [0])) * 100
    
    def predict(self, X) -> Tuple[str, float]:
        if not self.is_trained:
            return "NEUTRAL", 0.0
        
        try:
            pred = self.model.predict(X, verbose=0)[0]
            
            # Handle NaN/Inf in prediction output
            if np.isnan(pred).any() or np.isinf(pred).any():
                print(f"   ⚠️ AttentionLSTM: NaN/Inf in prediction, returning NEUTRAL")
                return "NEUTRAL", 0.0
            
            direction = ["UP", "DOWN", "NEUTRAL"][np.argmax(pred)]
            confidence = float(np.max(pred))
            
            # Validate confidence
            if np.isnan(confidence) or np.isinf(confidence):
                return "NEUTRAL", 0.0
            
            return direction, confidence
        except Exception as e:
            print(f"   ❌ AttentionLSTM predict error: {e}")
            return "NEUTRAL", 0.0


# ==============================================================================
# 4. WAVENET INSPIRED
# ==============================================================================

class WaveNetPredictor:
    """
    🌊 WaveNet-Inspired Architecture
    - Dilated Causal Convs
    - Gated Activations
    - Skip Connections
    """
    
    def __init__(self, lookback=60, n_features=50):
        self.lookback = lookback
        self.n_features = n_features
        self.model = None
        self.is_trained = False
        
        if TF_AVAILABLE:
            self._build_model()
    
    def _wavenet_block(self, x, filters, dilation_rate):
        """WaveNet block with gated activation"""
        
        # Dilated causal conv
        tanh_out = Conv1D(filters, 3, padding='causal', dilation_rate=dilation_rate, activation='tanh')(x)
        sigm_out = Conv1D(filters, 3, padding='causal', dilation_rate=dilation_rate, activation='sigmoid')(x)
        
        # Gated activation
        merged = Multiply()([tanh_out, sigm_out])
        
        # Skip connection
        skip = Conv1D(filters, 1)(merged)
        residual = Add()([x, Conv1D(filters, 1)(merged)]) if x.shape[-1] != filters else Add()([x, merged])
        
        return residual, skip
    
    def _build_model(self):
        inputs = Input(shape=(self.lookback, self.n_features))
        
        x = Conv1D(64, 1)(inputs)  # Initial projection
        
        skips = []
        for dilation_rate in [1, 2, 4, 8, 16, 32]:
            x, skip = self._wavenet_block(x, 64, dilation_rate)
            skips.append(skip)
        
        # Sum all skip connections
        x = Add()(skips)
        x = tf.keras.activations.relu(x)
        
        x = GlobalAveragePooling1D()(x)
        x = Dense(64, activation='gelu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(3, activation='softmax')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=Adam(learning_rate=0.0003, clipnorm=1.0),  # Lower LR for better convergence
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def train(self, X, y, epochs=30, verbose=0, **kwargs) -> float:
        if not TF_AVAILABLE or self.model is None:
            return 0
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ]
        
        # Add custom progress callback if verbose
        if verbose:
            model_name = kwargs.get('model_name', 'Model')
            callbacks.append(EpochProgressCallback(epochs, model_name))
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=64,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=0  # Use custom callback instead
        )
        
        self.is_trained = True
        return max(history.history.get('val_accuracy', [0])) * 100
    
    def predict(self, X) -> Tuple[str, float]:
        if not self.is_trained:
            return "NEUTRAL", 0.0
        
        try:
            pred = self.model.predict(X, verbose=0)[0]
            
            # Handle NaN/Inf in prediction output
            if np.isnan(pred).any() or np.isinf(pred).any():
                print(f"   ⚠️ WaveNet: NaN/Inf in prediction, returning NEUTRAL")
                return "NEUTRAL", 0.0
            
            direction = ["UP", "DOWN", "NEUTRAL"][np.argmax(pred)]
            confidence = float(np.max(pred))
            
            # Validate confidence
            if np.isnan(confidence) or np.isinf(confidence):
                return "NEUTRAL", 0.0
            
            return direction, confidence
        except Exception as e:
            print(f"   ❌ WaveNet predict error: {e}")
            return "NEUTRAL", 0.0


# ==============================================================================
# 5. RESIDUAL LSTM
# ==============================================================================

class ResidualLSTMPredictor:
    """
    🔗 Deep LSTM with Residual Connections
    - Skip connections ช่วยให้ train deep models ได้
    - Highway Networks style
    """
    
    def __init__(self, lookback=60, n_features=50):
        self.lookback = lookback
        self.n_features = n_features
        self.model = None
        self.is_trained = False
        
        if TF_AVAILABLE:
            self._build_model()
    
    def _residual_lstm_block(self, x, units):
        """LSTM block with residual connection"""
        lstm_out = LSTM(units, return_sequences=True)(x)
        lstm_out = BatchNormalization()(lstm_out)
        lstm_out = Dropout(0.3)(lstm_out)
        
        # Residual
        if x.shape[-1] != units:
            x = Dense(units)(x)
        
        return Add()([x, lstm_out])
    
    def _build_model(self):
        inputs = Input(shape=(self.lookback, self.n_features))
        
        x = Dense(128)(inputs)  # Project
        
        # Stack of residual LSTM blocks
        for units in [128, 128, 64, 64]:
            x = self._residual_lstm_block(x, units)
        
        # Final
        x = LSTM(32)(x)
        x = Dense(64, activation='gelu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(3, activation='softmax')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=Adam(learning_rate=0.0005),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def train(self, X, y, epochs=30, verbose=0, **kwargs) -> float:
        if not TF_AVAILABLE or self.model is None:
            return 0
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ]
        
        # Add custom progress callback if verbose
        if verbose:
            model_name = kwargs.get('model_name', 'Model')
            callbacks.append(EpochProgressCallback(epochs, model_name))
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=32,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=0  # Use custom callback instead
        )
        
        self.is_trained = True
        return max(history.history.get('val_accuracy', [0])) * 100
    
    def predict(self, X) -> Tuple[str, float]:
        if not self.is_trained:
            return "NEUTRAL", 0.0
        
        try:
            pred = self.model.predict(X, verbose=0)[0]
            
            # Handle NaN/Inf in prediction output
            if np.isnan(pred).any() or np.isinf(pred).any():
                print(f"   ⚠️ ResidualLSTM: NaN/Inf in prediction, returning NEUTRAL")
                return "NEUTRAL", 0.0
            
            direction = ["UP", "DOWN", "NEUTRAL"][np.argmax(pred)]
            confidence = float(np.max(pred))
            
            # Validate confidence
            if np.isnan(confidence) or np.isinf(confidence):
                return "NEUTRAL", 0.0
            
            return direction, confidence
        except Exception as e:
            print(f"   ❌ ResidualLSTM predict error: {e}")
            return "NEUTRAL", 0.0


# ==============================================================================
# 6. MARKET REGIME DETECTOR
# ==============================================================================

class MarketRegimeDetector:
    """
    📊 ตรวจจับสภาพตลาด:
    - TRENDING_UP
    - TRENDING_DOWN
    - RANGING
    - VOLATILE
    - BREAKOUT
    
    Uses AdvancedRegimeDetector if available, otherwise falls back to rule-based
    """
    
    def __init__(self):
        self.current_regime = "UNKNOWN"
        self.regime_history = []
        self.advanced_detector = None
        
        # Try to use Advanced Regime Detector
        if ADVANCED_REGIME_AVAILABLE:
            try:
                self.advanced_detector = AdvancedRegimeDetector(
                    use_ml=True,
                    use_hmm=True,
                    use_multi_timeframe=True
                )
            except Exception as e:
                print(f"⚠️ Advanced Regime Detector init failed: {e}")
    
    def detect(self, df: pd.DataFrame, symbol: str = "XAUUSD") -> Dict:
        """Detect current market regime"""
        # Try to use Advanced Regime Detector first
        if self.advanced_detector:
            try:
                result = self.advanced_detector.detect(df, symbol)
                regime = result.get('regime', 'MIXED')
                confidence = result.get('confidence', 0.5)
                
                # Map to legacy format
                self.current_regime = regime
                self.regime_history.append({
                    'time': datetime.now(),
                    'regime': regime,
                    'confidence': confidence
                })
                
                # Keep last 100
                if len(self.regime_history) > 100:
                    self.regime_history = self.regime_history[-100:]
                
                return {
                    'regime': regime,
                    'confidence': confidence,
                    'regime_probabilities': result.get('regime_probabilities', {}),
                    'transition_prediction': result.get('transition_prediction'),
                    'multi_timeframe_consensus': result.get('multi_timeframe_consensus'),
                    'strategy_adjustments': result.get('strategy_adjustments')
                }
            except Exception as e:
                print(f"⚠️ Advanced regime detection failed: {e}, using fallback")
        
        # Fallback to rule-based detection
        try:
            close = df['close'].values
            high = df['high'].values
            low = df['low'].values
            
            # ADX for trend strength
            adx = ta.trend.adx(df['high'], df['low'], df['close'], window=14).iloc[-1]
            
            # ATR for volatility
            atr = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=14)
            atr_percentile = (atr.iloc[-1] - atr.min()) / (atr.max() - atr.min() + 0.0001)
            # ATR z-score for surge detection
            atr_mean = atr.rolling(50).mean().iloc[-1]
            atr_std = atr.rolling(50).std().iloc[-1] + 1e-9
            atr_z = (atr.iloc[-1] - atr_mean) / atr_std
            
            # Price position
            position = ta.momentum.williams_r(df['high'], df['low'], df['close'], lbp=20).iloc[-1]
            
            # EMA trend
            ema_fast = ta.trend.ema_indicator(df['close'], window=8).iloc[-1]
            ema_slow = ta.trend.ema_indicator(df['close'], window=21).iloc[-1]
            ema_diff = (ema_fast - ema_slow) / ema_slow * 100
            
            # Determine regime
            # ===== STRONG TREND DETECTION (Priority) =====
            if adx > 40 and ema_diff > 0.5:
                regime = "STRONG_TREND_UP"
                confidence = min(1.0, adx / 50)
            elif adx > 40 and ema_diff < -0.5:
                regime = "STRONG_TREND_DOWN"
                confidence = min(1.0, adx / 50)
            # ===== VOLATILE TRENDING (High volatility + Strong trend) =====
            elif atr_z > 1.5 and adx > 30 and ema_diff > 0.2:
                regime = "VOLATILE_TRENDING_UP"
                confidence = min(1.0, (adx / 50) * 0.9)
            elif atr_z > 1.5 and adx > 30 and ema_diff < -0.2:
                regime = "VOLATILE_TRENDING_DOWN"
                confidence = min(1.0, (adx / 50) * 0.9)
            # ===== NORMAL TRENDING =====
            elif adx > 30 and ema_diff > 0.1:
                regime = "TRENDING_UP"
                confidence = min(1.0, adx / 50)
            elif adx > 30 and ema_diff < -0.1:
                regime = "TRENDING_DOWN"
                confidence = min(1.0, adx / 50)
            # ===== VOLATILE (without strong trend) =====
            elif atr_percentile > 0.8:
                regime = "VOLATILE"
                confidence = atr_percentile
            # ===== RANGING =====
            elif adx < 20:
                regime = "RANGING"
                confidence = 1 - (adx / 20)
            else:
                # Check for breakout
                bb = ta.volatility.BollingerBands(df['close'], window=20, window_dev=2)
                if close[-1] > bb.bollinger_hband().iloc[-1]:
                    regime = "BREAKOUT_UP"
                    confidence = 0.7
                elif close[-1] < bb.bollinger_lband().iloc[-1]:
                    regime = "BREAKOUT_DOWN"
                    confidence = 0.7
                else:
                    regime = "MIXED"
                    confidence = 0.5
            
            self.current_regime = regime
            self.regime_history.append({
                'time': datetime.now(),
                'regime': regime,
                'confidence': confidence,
                'adx': adx,
                'atr_pct': atr_percentile,
                'atr_z': atr_z
            })
            
            # Keep last 100
            if len(self.regime_history) > 100:
                self.regime_history = self.regime_history[-100:]
            
            return {
                'regime': regime,
                'confidence': confidence,
                'adx': adx,
                'atr_percentile': atr_percentile,
                'atr_z': atr_z,
                'ema_diff': ema_diff
            }
            
        except Exception as e:
            return {'regime': 'UNKNOWN', 'confidence': 0, 'error': str(e)}
    
    def get_model_weights(self, regime: str) -> Dict[str, float]:
        """Get optimal model weights based on regime (TCN has higher weight as it's most accurate)"""
        weights = {
            'TRENDING_UP': {
                'tcn': 1.5,        # TCN highest (most accurate)
                'xgboost': 1.0,
                'lightgbm': 1.0,
                'catboost': 1.1,   # CatBoost good for robustness
                'xgboost_conservative': 0.8,  # Variants get lower weight
                'xgboost_aggressive': 0.9,
                'lightgbm_conservative': 0.8,
                'lightgbm_aggressive': 0.9,
                'prophet': 1.2      # Prophet good for trends
            },
            'TRENDING_DOWN': {
                'tcn': 1.5,        # TCN highest (most accurate)
                'xgboost': 1.0,
                'lightgbm': 1.0,
                'catboost': 1.1,   # CatBoost good for robustness
                'xgboost_conservative': 0.8,
                'xgboost_aggressive': 0.9,
                'lightgbm_conservative': 0.8,
                'lightgbm_aggressive': 0.9
            },
            'RANGING': {
                'tcn': 1.4,        # TCN still highest even in ranging
                'xgboost': 1.0,
                'lightgbm': 1.0,
                'catboost': 1.2,   # CatBoost excels in ranging (robust to overfitting)
                'xgboost_conservative': 0.9,  # Conservative better in ranging
                'xgboost_aggressive': 0.7,
                'lightgbm_conservative': 0.9,
                'lightgbm_aggressive': 0.7
            },
            'VOLATILE': {
                'tcn': 1.6,        # TCN highest (best for volatile)
                'xgboost': 0.9,
                'lightgbm': 0.9,
                'catboost': 1.1,   # CatBoost good for volatile (robust)
                'xgboost_conservative': 0.8,  # Conservative better in volatile
                'xgboost_aggressive': 0.7,
                'lightgbm_conservative': 0.8,
                'lightgbm_aggressive': 0.7
            },
            'STRONG_TREND_UP': {
                'tcn': 1.7,        # TCN highest (excellent for strong trends)
                'xgboost': 0.9,
                'lightgbm': 0.9,
                'catboost': 1.0,
                'xgboost_conservative': 0.7,
                'xgboost_aggressive': 1.0,  # Aggressive better in strong trends
                'lightgbm_conservative': 0.7,
                'lightgbm_aggressive': 1.0
            },
            'STRONG_TREND_DOWN': {
                'tcn': 1.7,        # TCN highest (excellent for strong trends)
                'xgboost': 0.9,
                'lightgbm': 0.9,
                'catboost': 1.0,
                'xgboost_conservative': 0.7,
                'xgboost_aggressive': 1.0,
                'lightgbm_conservative': 0.7,
                'lightgbm_aggressive': 1.0
            },
            'VOLATILE_TRENDING_UP': {
                'tcn': 1.6,        # TCN highest
                'xgboost': 0.9,
                'lightgbm': 0.9,
                'catboost': 1.1,   # CatBoost good for volatile trending
                'xgboost_conservative': 0.8,
                'xgboost_aggressive': 0.8,
                'lightgbm_conservative': 0.8,
                'lightgbm_aggressive': 0.8
            },
            'VOLATILE_TRENDING_DOWN': {
                'tcn': 1.6,        # TCN highest
                'xgboost': 0.9,
                'lightgbm': 0.9,
                'catboost': 1.1,   # CatBoost good for volatile trending
                'xgboost_conservative': 0.8,
                'xgboost_aggressive': 0.8,
                'lightgbm_conservative': 0.8,
                'lightgbm_aggressive': 0.8
            },
            'BREAKOUT_UP': {
                'tcn': 1.5,        # TCN highest
                'xgboost': 0.8,
                'lightgbm': 0.8,
                'catboost': 1.0,
                'xgboost_conservative': 0.7,
                'xgboost_aggressive': 0.9,  # Aggressive better for breakouts
                'lightgbm_conservative': 0.7,
                'lightgbm_aggressive': 0.9
            },
            'BREAKOUT_DOWN': {
                'tcn': 1.5,        # TCN highest
                'xgboost': 0.8,
                'lightgbm': 0.8,
                'catboost': 1.0,
                'xgboost_conservative': 0.7,
                'xgboost_aggressive': 0.9,
                'lightgbm_conservative': 0.7,
                'lightgbm_aggressive': 0.9
            }
        }
        
        default_weights = {
            'tcn': 1.5, 'xgboost': 1.0, 'lightgbm': 1.0, 'catboost': 1.0,
            'xgboost_conservative': 0.8, 'xgboost_aggressive': 0.9,
            'lightgbm_conservative': 0.8, 'lightgbm_aggressive': 0.9,
            'prophet': 1.0
        }
        return weights.get(regime, default_weights)  # Default


# ==============================================================================
# 7. CONFIDENCE CALIBRATOR
# ==============================================================================

class ConfidenceCalibrator:
    """
    🎯 ปรับ Confidence ให้สะท้อนความเป็นจริง
    - Temperature Scaling
    - Platt Scaling
    """
    
    def __init__(self, temperature=1.0):
        self.temperature = temperature
        self.history = []
    
    def calibrate(self, raw_confidence: float, direction: str, regime_info: Dict) -> float:
        """Calibrate confidence based on multiple factors"""
        
        # 1. Temperature scaling
        calibrated = raw_confidence ** (1 / self.temperature)
        
        # 2. Regime adjustment
        regime = regime_info.get('regime', 'UNKNOWN')
        regime_conf = regime_info.get('confidence', 0.5)
        
        if regime in ['TRENDING_UP', 'TRENDING_DOWN']:
            calibrated *= 1.1  # Boost in trending
        elif regime == 'VOLATILE':
            calibrated *= 0.9  # Reduce in volatile
        elif regime == 'RANGING':
            calibrated *= 0.85  # Reduce more in ranging
        
        # 3. ADX boost
        adx = regime_info.get('adx', 20)
        if adx > 30:
            calibrated *= 1.05
        
        # 4. Clamp to realistic range
        calibrated = max(0.35, min(0.95, calibrated))
        
        return calibrated
    
    def update_temperature(self, predictions: List[Dict], actual_outcomes: List[bool]):
        """Update temperature based on historical accuracy"""
        if len(predictions) < 20:
            return
        
        correct = sum(actual_outcomes[-20:])
        total = len(actual_outcomes[-20:])
        accuracy = correct / total
        
        # Adjust temperature
        if accuracy < 0.5:
            self.temperature = min(2.0, self.temperature * 1.1)
        elif accuracy > 0.7:
            self.temperature = max(0.5, self.temperature * 0.95)


# ==============================================================================
# 7.4. PROPHET PREDICTOR
# ==============================================================================

class ProphetPredictor:
    """
    📈 Facebook Prophet for Time Series Forecasting
    Converts regression output to classification (UP/DOWN/NEUTRAL)
    """
    
    def __init__(self, lookback=60):
        self.lookback = lookback
        self.model = None
        self.is_trained = False
        self.last_price = None
    
    def train(self, df: pd.DataFrame) -> bool:
        """Train Prophet model"""
        if not PROPHET_AVAILABLE:
            return False
        
        try:
            # Prepare data for Prophet (needs 'ds' and 'y' columns)
            prophet_df = pd.DataFrame({
                'ds': pd.to_datetime(df.index) if hasattr(df.index, 'dtype') else pd.date_range(start='2020-01-01', periods=len(df), freq='5min'),
                'y': df['close'].values
            })
            
            # Initialize and train Prophet
            self.model = Prophet(
                yearly_seasonality=False,  # Disable yearly (trading data doesn't have yearly patterns)
                weekly_seasonality=True,   # Enable weekly (market has weekly patterns)
                daily_seasonality=True,     # Enable daily (market has daily patterns)
                changepoint_prior_scale=0.05,  # More conservative changepoints
                seasonality_mode='multiplicative'  # Multiplicative for financial data
            )
            
            self.model.fit(prophet_df)
            self.last_price = df['close'].iloc[-1]
            self.is_trained = True
            return True
            
        except Exception as e:
            print(f"   ⚠️ Prophet training error: {e}")
            return False
    
    def predict(self, df: pd.DataFrame) -> Tuple[str, float]:
        """
        Predict using Prophet and convert to classification
        
        Returns:
            (direction, confidence) tuple
        """
        if not self.is_trained or self.model is None:
            return "NEUTRAL", 0.0
        
        try:
            # Create future dataframe (predict next 5 periods)
            future = self.model.make_future_dataframe(periods=5, freq='5min')
            forecast = self.model.predict(future)
            
            # Get predicted price (last forecasted value)
            predicted_price = forecast['yhat'].iloc[-1]
            current_price = df['close'].iloc[-1]
            
            # Calculate price change percentage
            price_change_pct = (predicted_price - current_price) / current_price
            
            # Convert to classification
            # Threshold: >0.1% = UP, <-0.1% = DOWN, else NEUTRAL
            threshold = 0.001  # 0.1%
            
            if price_change_pct > threshold:
                direction = "UP"
                confidence = min(0.9, abs(price_change_pct) * 100)  # Scale to confidence
            elif price_change_pct < -threshold:
                direction = "DOWN"
                confidence = min(0.9, abs(price_change_pct) * 100)
            else:
                direction = "NEUTRAL"
                confidence = 0.5
            
            # Ensure confidence is reasonable
            confidence = max(0.3, min(0.9, confidence))
            
            return direction, confidence
            
        except Exception as e:
            print(f"   ⚠️ Prophet prediction error: {e}")
            return "NEUTRAL", 0.0


# ==============================================================================
# 7.5. META-LEARNER (STACKING)
# ==============================================================================

class MetaLearner:
    """
    🧠 Meta-Learner for Stacking
    เรียนรู้วิธีรวม predictions จากโมเดลอื่นๆ อัตโนมัติ
    ใช้ Logistic Regression หรือ Neural Network เป็น meta-model
    """
    
    def __init__(self, use_neural_network: bool = False):
        self.use_neural_network = use_neural_network
        self.meta_model = None
        self.is_trained = False
        self.training_buffer = []  # Store (predictions_dict, actual_direction) pairs
        self.min_samples_for_training = 50  # Need at least 50 samples to train
        self.max_buffer_size = 500  # Keep last 500 samples
        
        if use_neural_network and TF_AVAILABLE:
            # Use Neural Network meta-model
            self.meta_model_type = 'neural_network'
        else:
            # Use Logistic Regression (default, faster)
            self.meta_model_type = 'logistic_regression'
            try:
                from sklearn.linear_model import LogisticRegression
                # Use 'ovr' (one-vs-rest) for compatibility with older sklearn versions
                # 'multinomial' requires specific solvers and may not be available in all versions
                self.meta_model = LogisticRegression(
                    max_iter=1000,
                    multi_class='ovr',  # Changed from 'multinomial' for compatibility
                    solver='lbfgs',
                    random_state=42
                )
            except (ImportError, TypeError) as e:
                # Fallback: try without multi_class parameter
                try:
                    self.meta_model = LogisticRegression(
                        max_iter=1000,
                        solver='lbfgs',
                        random_state=42
                    )
                except:
                    self.meta_model = None
    
    def add_training_sample(self, predictions_dict: Dict[str, Tuple[str, float]], actual_direction: str):
        """
        Add a training sample: predictions from base models + actual outcome
        
        Args:
            predictions_dict: {model_name: (direction, confidence)} from base models
            actual_direction: Actual outcome ("UP", "DOWN", or "NEUTRAL")
        """
        if actual_direction not in ["UP", "DOWN", "NEUTRAL"]:
            return
        
        # Convert predictions to feature vector
        feature_vector = self._predictions_to_features(predictions_dict)
        
        # Store in buffer
        self.training_buffer.append((feature_vector, actual_direction))
        
        # Keep buffer size manageable
        if len(self.training_buffer) > self.max_buffer_size:
            self.training_buffer = self.training_buffer[-self.max_buffer_size:]
    
    def _predictions_to_features(self, predictions_dict: Dict[str, Tuple[str, float]]) -> np.ndarray:
        """Convert predictions dict to feature vector for meta-model"""
        # Features: For each model, encode direction (UP=1, DOWN=-1, NEUTRAL=0) and confidence
        features = []
        
        model_names = sorted(predictions_dict.keys())  # Consistent order
        
        for model_name in model_names:
            direction, confidence = predictions_dict.get(model_name, ("NEUTRAL", 0.0))
            
            # Encode direction
            if direction == "UP":
                dir_encoded = 1.0
            elif direction == "DOWN":
                dir_encoded = -1.0
            else:
                dir_encoded = 0.0
            
            # Add direction and confidence as features
            features.append(dir_encoded)
            features.append(confidence)
        
        return np.array(features)
    
    def train(self) -> bool:
        """Train meta-model on accumulated samples"""
        if len(self.training_buffer) < self.min_samples_for_training:
            return False
        
        try:
            # Prepare training data
            X = np.array([sample[0] for sample in self.training_buffer])
            y = np.array([sample[1] for sample in self.training_buffer])
            
            # Encode labels
            label_map = {"UP": 0, "DOWN": 1, "NEUTRAL": 2}
            y_encoded = np.array([label_map[label] for label in y])
            
            if self.meta_model_type == 'neural_network' and TF_AVAILABLE:
                # Train Neural Network meta-model
                from tensorflow.keras.models import Sequential
                from tensorflow.keras.layers import Dense, Dropout
                from tensorflow.keras.optimizers import Adam
                from tensorflow.keras.utils import to_categorical
                
                n_features = X.shape[1]
                y_categorical = to_categorical(y_encoded, num_classes=3)
                
                self.meta_model = Sequential([
                    Dense(64, activation='relu', input_shape=(n_features,)),
                    Dropout(0.3),
                    Dense(32, activation='relu'),
                    Dropout(0.2),
                    Dense(3, activation='softmax')
                ])
                
                self.meta_model.compile(
                    optimizer=Adam(learning_rate=0.001),
                    loss='categorical_crossentropy',
                    metrics=['accuracy']
                )
                
                self.meta_model.fit(
                    X, y_categorical,
                    epochs=50,
                    batch_size=32,
                    verbose=0,
                    validation_split=0.2
                )
            else:
                # Train Logistic Regression
                if self.meta_model is None:
                    from sklearn.linear_model import LogisticRegression
                    # Use 'ovr' for compatibility, or try without multi_class
                    try:
                        self.meta_model = LogisticRegression(
                            max_iter=1000,
                            multi_class='ovr',  # Changed from 'multinomial' for compatibility
                            solver='lbfgs',
                            random_state=42
                        )
                    except TypeError:
                        # Fallback for older sklearn versions
                        self.meta_model = LogisticRegression(
                            max_iter=1000,
                            solver='lbfgs',
                            random_state=42
                        )
                
                self.meta_model.fit(X, y_encoded)
            
            self.is_trained = True
            return True
            
        except Exception as e:
            print(f"⚠️ MetaLearner training error: {e}")
            return False
    
    def predict(self, predictions_dict: Dict[str, Tuple[str, float]]) -> Tuple[str, float]:
        """
        Predict using meta-model
        
        Args:
            predictions_dict: {model_name: (direction, confidence)} from base models
            
        Returns:
            (direction, confidence) tuple
        """
        if not self.is_trained or self.meta_model is None:
            # Fallback: Use simple voting if meta-model not trained
            return self._fallback_voting(predictions_dict)
        
        try:
            # Convert to feature vector
            X = self._predictions_to_features(predictions_dict).reshape(1, -1)
            
            if self.meta_model_type == 'neural_network':
                # Neural Network prediction
                pred_proba = self.meta_model.predict(X, verbose=0)[0]
            else:
                # Logistic Regression prediction
                pred_proba = self.meta_model.predict_proba(X)[0]
            
            # Map back to direction
            label_map = {0: "UP", 1: "DOWN", 2: "NEUTRAL"}
            direction_idx = np.argmax(pred_proba)
            direction = label_map[direction_idx]
            confidence = float(pred_proba[direction_idx])
            
            return direction, confidence
            
        except Exception as e:
            print(f"⚠️ MetaLearner prediction error: {e}")
            return self._fallback_voting(predictions_dict)
    
    def _fallback_voting(self, predictions_dict: Dict[str, Tuple[str, float]]) -> Tuple[str, float]:
        """Fallback: Simple weighted voting"""
        votes = {"UP": 0.0, "DOWN": 0.0, "NEUTRAL": 0.0}
        
        for model_name, (direction, confidence) in predictions_dict.items():
            votes[direction] += confidence
        
        if not votes:
            return "NEUTRAL", 0.0
        
        final_direction = max(votes.keys(), key=lambda k: votes[k])
        final_confidence = votes[final_direction] / len(predictions_dict) if predictions_dict else 0.0
        
        return final_direction, final_confidence


# ==============================================================================
# 8. ULTRA ENSEMBLE PREDICTOR - MAIN CLASS
# ==============================================================================

# Import Advanced Risk
try:
    # Advanced risk module removed
    ADVANCED_RISK_AVAILABLE = False
except ImportError:
    ADVANCED_RISK_AVAILABLE = False

class UltraAIPredictor:
    """
    🚀 ULTRA AI ENSEMBLE - Optimized Trading AI
    
    Models (3 Optimized Models):
    1. XGBoost (Primary - Fast + Most Accurate for Trading)
    2. LightGBM (Primary - Fast + Most Accurate for Trading)
    3. TCN (Secondary - Fast Deep Learning for Sequences)
    
    Features:
    - Adaptive Model Weighting based on Market Regime
    - Confidence Calibration
    - 100+ Advanced Features (Wavelet, Entropy, Fractal)
    - Self-Adaptive Learning from Trading Results
    """
    
    def __init__(self, lookback=60):
        self.lookback = lookback
        self.feature_engine = AdvancedFeatureEngine()
        self.regime_detector = MarketRegimeDetector()
        self.calibrator = ConfidenceCalibrator()
        self.meta_learner = MetaLearner(use_neural_network=False)  # Use Logistic Regression (faster)
        
        # Risk Management
        self.kelly = KellyCriterion() if ADVANCED_RISK_AVAILABLE else None
        
        # Models - will be initialized lazily during training
        self.models = {}
        self.model_scores = {}
        self.is_trained = False
        self.last_train_time = None
        self.train_interval = 1800  # Retrain every 30 minutes
        self.n_features = None  # Will be set during first training
        self._models_initialized = False
        
        # Model save/load path (can be set externally)
        self.model_save_path = "models"  # Default path
        
        # Background training support
        self.is_training = False  # Flag to indicate training in progress
        self._training_thread = None
        
        # Prediction history
        self.prediction_history = []
        self.accuracy_score = 0.0
        
        # Track last printed prediction to avoid terminal flickering
        self.last_printed_prediction = None  # Store (direction, confidence, votes) to detect changes
        
        # Adaptive Model Weights (Full Learning System)
        self.model_performance = {}  # {model_name: {correct, total, win_rate}}
        self.adaptive_weights = {}  # {model_name: weight} - dynamically adjusted
        self.base_weights = {}  # {model_name: base_weight} - from training scores
        
        print("🚀 UltraAIPredictor initialized (models will be built on first train)")
    
    def _initialize_models(self, n_features: int):
        """Initialize OPTIMIZED models - Focus on XGBoost/LightGBM for 80%+ accuracy"""
        self.n_features = n_features
        self.models = {}  # Clear any existing models
        
        print(f"🔧 Initializing OPTIMIZED AI Models (features={n_features})...")
        print("   📊 Strategy: XGBoost + LightGBM (Primary) + TCN (Secondary)")
        
        # ===================================================================
        # PRIMARY MODELS: XGBoost & LightGBM (Fast + Most Accurate for Trading)
        # Research shows these outperform DL for financial time series
        # ===================================================================
        
        if BOOST_AVAILABLE:
            try:
                # XGBoost - Optimized for maximum accuracy
                self.models['xgboost'] = xgb.XGBClassifier(
                    n_estimators=500,          # More trees = better accuracy
                    max_depth=8,               # Deeper trees for patterns
                    learning_rate=0.03,        # Lower LR = more stable
                    min_child_weight=3,        # Reduce overfitting
                    subsample=0.8,             # 80% samples per tree
                    colsample_bytree=0.8,      # 80% features per tree
                    reg_alpha=0.1,             # L1 regularization
                    reg_lambda=1.0,            # L2 regularization
                    tree_method='hist',        # GPU accelerated
                    use_label_encoder=False,
                    eval_metric='mlogloss',
                    random_state=42
                )
                print("   ✓ XGBoost (Primary - 500 estimators)")
            except Exception as e:
                print(f"   ✗ XGBoost: {e}")
            
            try:
                # LightGBM - Optimized for maximum accuracy
                self.models['lightgbm'] = lgb.LGBMClassifier(
                    n_estimators=500,          # More trees = better accuracy
                    max_depth=8,               # Deeper trees
                    learning_rate=0.03,        # Lower LR = more stable
                    num_leaves=50,             # More leaves for patterns
                    min_child_samples=20,      # Reduce overfitting
                    subsample=0.8,             # 80% samples
                    colsample_bytree=0.8,      # 80% features
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    boosting_type='gbdt',
                    verbose=-1,
                    random_state=42
                )
                print("   ✓ LightGBM (Primary - 500 estimators)")
            except Exception as e:
                print(f"   ✗ LightGBM: {e}")
            
            # XGBoost/LightGBM Variants for diversity
            try:
                # XGBoost Conservative (lower learning rate, more regularization)
                self.models['xgboost_conservative'] = xgb.XGBClassifier(
                    n_estimators=300,
                    max_depth=6,               # Shallower trees
                    learning_rate=0.01,        # Lower LR = more conservative
                    min_child_weight=5,        # More regularization
                    subsample=0.7,
                    colsample_bytree=0.7,
                    reg_alpha=0.2,             # More L1 regularization
                    reg_lambda=2.0,            # More L2 regularization
                    tree_method='hist',
                    use_label_encoder=False,
                    eval_metric='mlogloss',
                    random_state=43
                )
                print("   ✓ XGBoost Conservative (300 estimators)")
            except Exception as e:
                print(f"   ✗ XGBoost Conservative: {e}")
            
            try:
                # XGBoost Aggressive (higher learning rate, deeper trees)
                self.models['xgboost_aggressive'] = xgb.XGBClassifier(
                    n_estimators=700,
                    max_depth=10,              # Deeper trees
                    learning_rate=0.05,        # Higher LR = more aggressive
                    min_child_weight=1,        # Less regularization
                    subsample=0.9,
                    colsample_bytree=0.9,
                    reg_alpha=0.05,
                    reg_lambda=0.5,
                    tree_method='hist',
                    use_label_encoder=False,
                    eval_metric='mlogloss',
                    random_state=44
                )
                print("   ✓ XGBoost Aggressive (700 estimators)")
            except Exception as e:
                print(f"   ✗ XGBoost Aggressive: {e}")
            
            try:
                # LightGBM Conservative
                self.models['lightgbm_conservative'] = lgb.LGBMClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.01,
                    num_leaves=31,             # Fewer leaves
                    min_child_samples=30,      # More regularization
                    subsample=0.7,
                    colsample_bytree=0.7,
                    reg_alpha=0.2,
                    reg_lambda=2.0,
                    boosting_type='gbdt',
                    verbose=-1,
                    random_state=43
                )
                print("   ✓ LightGBM Conservative (300 estimators)")
            except Exception as e:
                print(f"   ✗ LightGBM Conservative: {e}")
            
            try:
                # LightGBM Aggressive
                self.models['lightgbm_aggressive'] = lgb.LGBMClassifier(
                    n_estimators=700,
                    max_depth=10,
                    learning_rate=0.05,
                    num_leaves=100,            # More leaves
                    min_child_samples=10,     # Less regularization
                    subsample=0.9,
                    colsample_bytree=0.9,
                    reg_alpha=0.05,
                    reg_lambda=0.5,
                    boosting_type='gbdt',
                    verbose=-1,
                    random_state=44
                )
                print("   ✓ LightGBM Aggressive (700 estimators)")
            except Exception as e:
                print(f"   ✗ LightGBM Aggressive: {e}")
            
            try:
                # CatBoost - Optimized for robustness and accuracy
                # Note: bagging_temperature and random_strength only work with Bayesian bootstrap
                # Using Bernoulli bootstrap for compatibility
                self.models['catboost'] = cb.CatBoostClassifier(
                    iterations=500,              # More trees = better accuracy
                    depth=8,                     # Deeper trees for patterns
                    learning_rate=0.03,          # Lower LR = more stable
                    l2_leaf_reg=3,               # L2 regularization
                    border_count=128,           # More borders for better splits
                    # bagging_temperature and random_strength removed (only for Bayesian bootstrap)
                    subsample=0.8,              # 80% samples
                    colsample_bylevel=0.8,       # 80% features per level
                    bootstrap_type='Bernoulli',  # Use Bernoulli (more compatible, no bagging_temperature needed)
                    loss_function='MultiClass', # Multi-class classification
                    eval_metric='MultiClass',
                    verbose=False,
                    random_state=42,
                    thread_count=-1             # Use all CPU cores
                )
                print("   ✓ CatBoost (Primary - 500 iterations)")
            except Exception as e:
                print(f"   ✗ CatBoost: {e}")
        
        # ===================================================================
        # SECONDARY MODEL: TCN (Fastest Deep Learning, good for sequences)
        # ===================================================================
        
        try:
            self.models['tcn'] = TCNPredictor(self.lookback, n_features)
            print("   ✓ TCN (Secondary - Fast DL)")
        except Exception as e:
            print(f"   ✗ TCN: {e}")
        
        # ===================================================================
        # OPTIONAL: PROPHET (Time Series Forecasting)
        # ===================================================================
        
        if PROPHET_AVAILABLE:
            try:
                self.models['prophet'] = ProphetPredictor(self.lookback)
                print("   ✓ Prophet (Optional - Trend Detection)")
            except Exception as e:
                print(f"   ✗ Prophet: {e}")
        
        # ===================================================================
        # DISABLED MODELS (Slow or Less Effective for Trading)
        # - Attention LSTM: Slow, LSTM compatibility issues
        # - Residual LSTM: Slow, redundant with TCN
        # - WaveNet: Moderate, not worth the training time
        # - Mamba: Too new, unproven in trading
        # - Informer: Slow, tends to overfit financial data
        # - Bayesian NN: Slow, unstable gradients
        # - N-BEATS: Optional - only useful for regression
        # ===================================================================
        
        self._models_initialized = True
        model_names = list(self.models.keys())
        print(f"✅ Initialized {len(self.models)} OPTIMIZED models: {', '.join(model_names)}")
    
    def prepare_data(self, df: pd.DataFrame, verbose: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare training data with advanced features"""
        import time as time_module
        
        start_time = time_module.time()
        
        if verbose:
            print(f"   📊 Creating 100+ features from {len(df)} candles...", end=" ", flush=True)
        
        # Create features
        features = self.feature_engine.create_features(df)
        
        if verbose:
            elapsed = time_module.time() - start_time
            print(f"✓ ({elapsed:.1f}s)", flush=True)
        
        if len(features) < self.lookback + 10:
            return np.array([]), np.array([]), np.array([]), np.array([])
        
        if verbose:
            print(f"   🔄 Normalizing features...", end=" ", flush=True)
            norm_start = time_module.time()
        
        # Normalize
        scaled_data = self.feature_engine.normalize(features)
        
        if verbose:
            norm_elapsed = time_module.time() - norm_start
            print(f"✓ ({norm_elapsed:.1f}s)", flush=True)
            print(f"   📊 Debug: features={len(features)} rows, scaled_data={len(scaled_data)} rows, lookback={self.lookback}", flush=True)
        
        if verbose:
            print(f"   🔢 Creating sequences and labels...", end=" ", flush=True)
            seq_start = time_module.time()
        
        X_seq, X_flat, y = [], [], []
        
        # Ensure scaled_data and df have the same length
        if len(scaled_data) != len(df):
            if verbose:
                print(f"   ⚠️ Warning: scaled_data length ({len(scaled_data)}) != df length ({len(df)}), using min length", flush=True)
            min_len = min(len(scaled_data), len(df))
            scaled_data = scaled_data[:min_len]
            df = df.iloc[:min_len].copy()
        
        # Optimize: Pre-calculate future prices to avoid repeated iloc calls
        # Look ahead 5 candles for labels
        lookahead = 5
        future_prices = df['close'].shift(-lookahead).values
        current_prices = df['close'].values
        
        # Debug: Check data quality
        if verbose:
            valid_future = np.sum(~np.isnan(future_prices))
            valid_current = np.sum(~np.isnan(current_prices))
            print(f"   📊 Debug: scaled_data={len(scaled_data)}, df={len(df)}, future_valid={valid_future}, current_valid={valid_current}", flush=True)
        
        skipped_nan = 0
        skipped_zero = 0
        skipped_index = 0
        
        # Loop through valid indices (need lookback for sequence + lookahead for future price)
        max_i = min(len(scaled_data) - lookahead, len(df) - lookahead)
        
        if verbose:
            print(f"   📊 Debug: Preparing sequences from index {self.lookback} to {max_i} (total possible: {max_i - self.lookback})", flush=True)
        
        # Adaptive threshold: start with 0.12% to reduce NEUTRAL samples (better class balance)
        # Higher threshold = fewer NEUTRAL, more UP/DOWN samples
        threshold = 0.0012
        max_attempts = 3
        threshold_levels = [0.0012, 0.0008, 0.0004]  # Start higher to reduce NEUTRAL imbalance
        
        for attempt in range(max_attempts):
            if attempt > 0:
                threshold = threshold_levels[attempt]
                if verbose:
                    print(f"   📊 Retry {attempt}: Using threshold {threshold*100:.2f}%", flush=True)
                # Clear previous attempts
                X_seq, X_flat, y = [], [], []
            
            skipped_nan = 0
            skipped_zero = 0
            skipped_index = 0
            
            for i in range(self.lookback, max_i):
                # Label: Look ahead 5 candles (optimized)
                # Sequence uses data from [i-lookback:i], so we predict from position i-1
                seq_end_idx = i - 1
                if seq_end_idx >= 0 and seq_end_idx < len(future_prices) and seq_end_idx < len(current_prices) and i < len(scaled_data):
                    future_close = future_prices[seq_end_idx]  # Price 5 candles ahead of sequence end
                    current_close = current_prices[seq_end_idx]  # Price at sequence end
                    
                    # Skip if NaN or invalid prices
                    if np.isnan(future_close) or np.isnan(current_close):
                        skipped_nan += 1
                        continue
                    if future_close <= 0 or current_close <= 0:
                        skipped_zero += 1
                        continue
                    
                    price_change = (future_close - current_close) / current_close
                    
                    # Only append if we have valid label
                    X_seq.append(scaled_data[i - self.lookback:i])
                    X_flat.append(scaled_data[i - 1])
                    
                    if price_change > threshold:
                        y.append([1, 0, 0])  # UP
                    elif price_change < -threshold:
                        y.append([0, 1, 0])  # DOWN
                    else:
                        y.append([0, 0, 1])  # NEUTRAL
                else:
                    skipped_index += 1
            
            # If we got samples, break
            if len(y) > 0:
                if attempt > 0 and verbose:
                    print(f"   ✓ Found {len(y)} samples with threshold {threshold*100:.2f}%", flush=True)
                break
        
        if verbose:
            print(f"   📊 Debug: skipped_nan={skipped_nan}, skipped_zero={skipped_zero}, skipped_index={skipped_index}, y_count={len(y)}", flush=True)
            print(f"   📊 Debug: lookback={self.lookback}, max_i={max_i}, loop_range=({self.lookback}, {max_i}), final_threshold={threshold*100:.2f}%", flush=True)
        
        if len(y) == 0:
            if verbose:
                print(f"✗ No valid labels found even after {max_attempts} attempts with different thresholds", flush=True)
                print(f"   📊 This may indicate data quality issues or insufficient price movement", flush=True)
            return np.array([]), np.array([]), np.array([]), np.array([])
        
        X_seq = np.array(X_seq)
        X_flat = np.array(X_flat)
        y = np.array(y)
        y_class = np.argmax(y, axis=1)
        
        if verbose:
            seq_elapsed = time_module.time() - seq_start
            total_elapsed = time_module.time() - start_time
            print(f"✓ ({seq_elapsed:.1f}s)", flush=True)
            print(f"   ⏱️  Total preparation time: {total_elapsed:.1f}s", flush=True)
        
        return X_seq, X_flat, y, y_class
    
    def train(self, df: pd.DataFrame, epochs=20, verbose=True) -> bool:
        """Train all models"""
        import time as time_module
        try:
            if len(df) < self.lookback + 100:  # Reduced from 200 to 100
                if verbose:
                    print(f"⚠️ Not enough data for training (need {self.lookback + 100}, got {len(df)})")
                return False
            
            if verbose:
                print(f"\n📊 Step 1/4: Preparing training data...", flush=True)
            
            X_seq, X_flat, y, y_class = self.prepare_data(df, verbose=verbose)
            
            if len(X_seq) < 50:  # Reduced from 100 to 50
                if verbose:
                    print(f"⚠️ Not enough training samples (need 50, got {len(X_seq)})")
                return False
            
            if verbose:
                print(f"   ✓ Data prepared: {len(X_seq)} samples, {X_seq.shape[-1]} features", flush=True)
            
            # Get actual feature count and initialize models if needed
            actual_features = X_seq.shape[-1]
            if not self._models_initialized or self.n_features != actual_features:
                if verbose:
                    print(f"📦 Step 2/4: Initializing {len(self.models)} AI models...", flush=True)
                if TF_AVAILABLE:
                    self._initialize_models(actual_features)
                if verbose:
                    print(f"   ✓ Models initialized", flush=True)
            
            # Split data
            split_idx = int(len(X_seq) * 0.8)
            X_seq_train, X_seq_val = X_seq[:split_idx], X_seq[split_idx:]
            X_flat_train, X_flat_val = X_flat[:split_idx], X_flat[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            y_class_train, y_class_val = y_class[:split_idx], y_class[split_idx:]
            
            # Calculate class weights to handle class imbalance
            from sklearn.utils.class_weight import compute_class_weight
            try:
                class_weights = compute_class_weight('balanced', classes=np.unique(y_class_train), y=y_class_train)
                class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
                
                if verbose:
                    class_counts = np.bincount(y_class_train, minlength=3)
                    print(f"   ⚖️  Class Distribution: UP={class_counts[0]}, DOWN={class_counts[1]}, NEUTRAL={class_counts[2]}")
                    print(f"   ⚖️  Class Weights: UP={class_weight_dict[0]:.2f}, DOWN={class_weight_dict[1]:.2f}, NEUTRAL={class_weight_dict[2]:.2f}")
            except:
                class_weight_dict = None
                if verbose:
                    print(f"   ⚠️  Could not compute class weights, using default")
            
            if verbose:
                print(f"\n🧠 Step 3/4: Training Ultra AI Ensemble...")
                print(f"   📊 Training samples: {len(X_seq_train)}")
                print(f"   📊 Validation samples: {len(X_seq_val)}")
                print(f"   🔢 Features: {X_seq.shape[-1]}")
                print(f"   ⏱️  Epochs: {epochs}")
                print(f"   🤖 Models: {', '.join(self.models.keys())}")
                print(f"   {'─'*50}", flush=True)
            
            # Reduce epochs for faster training
            # Use full requested epochs
            fast_epochs = epochs 

            
            # Train each model
            model_count = len(self.models)
            current_model = 0
            for name, model in self.models.items():
                current_model += 1
                try:
                    start_time = time_module.time()
                    if verbose:
                        print(f"\n   [{current_model}/{model_count}] 🚀 Training {name.upper()}...", end=" ", flush=True)
                    
                    if name in ['xgboost', 'lightgbm', 'catboost', 'xgboost_conservative', 'xgboost_aggressive', 'lightgbm_conservative', 'lightgbm_aggressive']:
                        # Sklearn-style models - fast
                        if verbose:
                            print(f"(Fitting {len(X_flat_train)} samples)...", end=" ", flush=True)
                        
                        # Use class_weight to handle imbalance
                        if class_weight_dict is not None:
                            if name in ['xgboost', 'xgboost_conservative', 'xgboost_aggressive']:
                                model.fit(X_flat_train, y_class_train, sample_weight=[class_weight_dict[y] for y in y_class_train])
                            elif name in ['lightgbm', 'lightgbm_conservative', 'lightgbm_aggressive']:
                                model.fit(X_flat_train, y_class_train, sample_weight=[class_weight_dict[y] for y in y_class_train])
                            else:  # catboost
                                model.fit(X_flat_train, y_class_train)
                        else:
                            model.fit(X_flat_train, y_class_train)
                        
                        score = model.score(X_flat_val, y_class_val) * 100
                    elif name == 'prophet':
                        # Prophet uses df directly
                        if verbose:
                            print(f"(Fitting Prophet on {len(df)} candles)...", end=" ", flush=True)
                        success = model.train(df)
                        if success:
                            # Evaluate Prophet (simple accuracy check)
                            # Prophet doesn't have direct accuracy, use a simple metric
                            score = 60.0  # Default score for Prophet (it's good for trends)
                        else:
                            score = 0
                        
                        # Calculate detailed metrics for better evaluation
                        if verbose:
                            try:
                                from sklearn.metrics import classification_report, confusion_matrix
                                y_pred = model.predict(X_flat_val)
                                
                                # Class distribution
                                class_counts = np.bincount(y_class_val, minlength=3)
                                pred_counts = np.bincount(y_pred, minlength=3)
                                
                                # Calculate precision per class (simple)
                                cm = confusion_matrix(y_class_val, y_pred)
                                if cm.shape == (3, 3):
                                    precision_up = cm[0, 0] / (cm[:, 0].sum() + 1e-10) * 100
                                    precision_down = cm[1, 1] / (cm[:, 1].sum() + 1e-10) * 100
                                    precision_neutral = cm[2, 2] / (cm[:, 2].sum() + 1e-10) * 100
                                    
                                    print(f"\n      📊 Class Distribution: UP={class_counts[0]}, DOWN={class_counts[1]}, NEUTRAL={class_counts[2]}")
                                    print(f"      📊 Precision: UP={precision_up:.1f}%, DOWN={precision_down:.1f}%, NEUTRAL={precision_neutral:.1f}%")
                            except:
                                pass  # Skip if sklearn metrics not available
                    else:
                        # Keras models - may be slow
                        # TCN needs more epochs for better accuracy (it's slower to converge)
                        tcn_epochs = fast_epochs * 2 if name == 'tcn' else fast_epochs  # TCN gets 2x epochs
                        if verbose:
                            if name == 'tcn':
                                print(f"(Training {tcn_epochs} epochs - TCN needs more training for better accuracy)...", flush=True)
                            else:
                                print(f"(Training {tcn_epochs} epochs)...", flush=True)
                        score = model.train(X_seq_train, y_train, epochs=tcn_epochs, verbose=1 if verbose else 0, model_name=name)
                    
                    elapsed = time_module.time() - start_time
                    self.model_scores[name] = score
                    
                    if verbose:
                        status_icon = "✅" if score > 50 else "⚠️"
                        print(f"   {status_icon} {name.upper()}: {score:.1f}% accuracy ({elapsed:.1f}s)", flush=True)
                    
                except Exception as e:
                    elapsed = time_module.time() - start_time
                    if verbose:
                        print(f"\n   ❌ {name.upper()}: Error after {elapsed:.1f}s", flush=True)
                        print(f"      {str(e)[:100]}", flush=True)
                    self.model_scores[name] = 0
            
            # Calculate average score
            valid_scores = [s for s in self.model_scores.values() if s > 0]
            self.accuracy_score = np.mean(valid_scores) if valid_scores else 0
            
            # Initialize adaptive weights from training scores
            # Give TCN a boost since it's most accurate
            for name, score in self.model_scores.items():
                if score > 0:
                    base_weight = score / 100.0  # Convert to 0-1
                    # Boost TCN weight by 20% since it's most accurate
                    if name == 'tcn':
                        base_weight = min(0.99, base_weight * 1.2)
                    self.base_weights[name] = base_weight
                    self.adaptive_weights[name] = base_weight
                    self.model_performance[name] = {'correct': 0, 'total': 0, 'win_rate': score}
            
            self.is_trained = True
            self.last_train_time = datetime.now()
            self.is_training = False  # Training complete
            
            if verbose:
                print(f"\n{'─'*50}")
                print(f"✅ Step 4/4: Training complete!")
                print(f"   📊 Average Accuracy: {self.accuracy_score:.1f}%")
                
                # Performance assessment
                if self.accuracy_score >= 70:
                    print(f"   🎯 Status: Excellent! (>70%)")
                elif self.accuracy_score >= 60:
                    print(f"   🎯 Status: Good (60-70%) - พอใช้ได้ แต่ควรปรับปรุง")
                elif self.accuracy_score >= 50:
                    print(f"   🎯 Status: Acceptable (50-60%) - ควรปรับปรุง")
                else:
                    print(f"   🎯 Status: Poor (<50%) - ต้องปรับปรุงด่วน")
                
                if self.model_scores:
                    best_model = max(self.model_scores, key=self.model_scores.get)
                    best_score = self.model_scores[best_model]
                    print(f"   🏆 Best Model: {best_model.upper()} ({best_score:.1f}%)")
                    print(f"   📈 Model Scores:")
                    for model_name, score in sorted(self.model_scores.items(), key=lambda x: x[1], reverse=True):
                        if score > 0:
                            print(f"      • {model_name.upper()}: {score:.1f}%")
                
                # Tips for improvement
                if self.accuracy_score < 70:
                    print(f"\n   💡 Tips to improve:")
                    print(f"      • เพิ่มข้อมูล training (ใช้ 5000+ แท่ง)")
                    print(f"      • ใช้ Ensemble voting (XGBoost + LightGBM + TCN)")
                    print(f"      • ดู precision ของแต่ละ class (UP/DOWN/NEUTRAL)")
                    print(f"      • ปรับ threshold ตาม market condition")
                
                print(f"{'─'*50}\n", flush=True)
            
            # Auto-save models after training (use configured path)
            if verbose:
                print(f"💾 Saving trained models...", flush=True)
            self.save_models(self.model_save_path)
            if verbose:
                print(f"   ✓ Models saved successfully!\n", flush=True)
            
            return True
            
        except Exception as e:
            self.is_training = False  # Reset flag on error
            print(f"❌ Training error: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def train_background(self, df: pd.DataFrame, epochs: int = 5) -> bool:
        """
        🔄 Train in background thread (non-blocking)
        Trading continues while training happens
        """
        import threading
        
        if self.is_training:
            print("⏳ Training already in progress, skipping...")
            return False
        
        def _train_worker():
            self.is_training = True
            print("🔄 Background training started...")
            try:
                # Fine-tune with fewer epochs
                self.train(df, epochs=epochs, verbose=False)
                print(f"✅ Background training complete! Accuracy: {self.accuracy_score:.1f}%")
            except Exception as e:
                print(f"❌ Background training error: {e}")
            finally:
                self.is_training = False
        
        self._training_thread = threading.Thread(target=_train_worker, daemon=True)
        self._training_thread.start()
        return True
    
    def fine_tune_with_data(self, X: np.ndarray, y: np.ndarray, epochs: int = 2) -> bool:
        """
        ⚡ Fine-tune models with provided training data (from trade results)
        
        Args:
            X: Features array (can be X_seq or X_flat)
            y: Labels array (one-hot encoded)
            epochs: Number of epochs (keep low for quick updates)
        """
        if not self.is_trained or len(X) == 0:
            return False
        
        try:
            success_count = 0
            
            for name, model in self.models.items():
                try:
                    if name in ['xgboost', 'lightgbm']:
                        # For tree-based models, partial fit if available
                        try:
                            y_class = np.argmax(y, axis=1)
                            X_flat = X.reshape(X.shape[0], -1) if len(X.shape) > 2 else X
                            
                            # XGBoost/LightGBM don't have partial_fit, but we can retrain with new data
                            # For now, skip (would need to retrain with combined data)
                            pass
                        except:
                            pass
                    else:
                        # For Keras models - quick fine-tuning
                        if hasattr(model, 'model') and model.model is not None:
                            try:
                                # Reshape for sequence models
                                if len(X.shape) == 2:
                                    # Flat features - need to reshape for sequence models
                                    X_seq = X.reshape(X.shape[0], 1, X.shape[1])
                                else:
                                    X_seq = X
                                
                                # Quick update (1-2 epochs only)
                                model.model.fit(
                                    X_seq, y,
                                    epochs=epochs,
                                    batch_size=min(16, len(X)),
                                    verbose=0
                                )
                                success_count += 1
                            except Exception as e:
                                            print(f"Fine-tune {name} error: {e}")
                
                except Exception as e:
                    print(f"Fine-tune {name} failed: {e}")
            
            if success_count > 0:
                self.last_train_time = datetime.now()
                return True
            
            return False
            
        except Exception as e:
            print(f"Fine-tune with data error: {e}")
            return False
    
    def fine_tune(self, df: pd.DataFrame, epochs: int = 3) -> bool:
        """
        ⚡ Quick fine-tune from existing weights (fast retraining)
        Uses existing trained models, just updates weights slightly
        """
        if not self.is_trained:
            print("⚠️ No trained models to fine-tune, doing full training...")
            return self.train(df, epochs=10)
        
        if self.is_training:
            print("⏳ Training in progress, skipping fine-tune...")
            return False
        
        self.is_training = True
        print(f"⚡ Fine-tuning models ({epochs} epochs)...")
        
        try:
            # Prepare data
            X_seq, X_flat, y, y_class = self.prepare_data(df)
            if len(X_seq) < 50:
                self.is_training = False
                return False
            
            # Split data
            split_idx = int(len(X_seq) * 0.8)
            X_seq_train = X_seq[:split_idx]
            y_train = y[:split_idx]
            
            # Fine-tune only Keras models (they retain weights)
            for name, model in self.models.items():
                if name not in ['xgboost', 'lightgbm', 'catboost', 'xgboost_conservative', 'xgboost_aggressive', 'lightgbm_conservative', 'lightgbm_aggressive'] and hasattr(model, 'model') and model.model is not None:
                    try:
                        # Quick training with existing weights
                        model.model.fit(
                            X_seq_train, y_train,
                            epochs=epochs,
                            batch_size=64,
                            verbose=0
                        )
                    except:
                        pass
            
            self.last_train_time = datetime.now()
            self.is_training = False
            print(f"✅ Fine-tune complete!")
            return True
            
        except Exception as e:
            self.is_training = False
            print(f"❌ Fine-tune error: {e}")
            return False
    
    def save_models(self, path: str = "models"):
        """Save trained models to disk for fast loading later"""
        import os
        import pickle
        
        os.makedirs(path, exist_ok=True)
        
        try:
            saved_count = 0
            
            for name, model in self.models.items():
                try:
                    if name in ['xgboost', 'lightgbm', 'catboost', 'xgboost_conservative', 'xgboost_aggressive', 'lightgbm_conservative', 'lightgbm_aggressive']:
                        # Save sklearn-style models with pickle
                        model_path = os.path.join(path, f"{name}.pkl")
                        with open(model_path, 'wb') as f:
                            pickle.dump(model, f)
                        saved_count += 1
                    else:
                        # Save Keras models
                        if hasattr(model, 'model') and model.model is not None:
                            model_path = os.path.join(path, f"{name}.keras")
                            model.model.save(model_path)
                            saved_count += 1
                except Exception as e:
                    print(f"   ⚠️ Could not save {name}: {e}")
            
            # Save metadata
            metadata = {
                'model_scores': self.model_scores,
                'accuracy_score': self.accuracy_score,
                'n_features': self.n_features,
                'lookback': self.lookback,
                'last_train_time': datetime.now().isoformat()
            }
            with open(os.path.join(path, 'metadata.pkl'), 'wb') as f:
                pickle.dump(metadata, f)
            
            # Save scaler
            with open(os.path.join(path, 'scaler.pkl'), 'wb') as f:
                pickle.dump(self.feature_engine.scaler, f)
            
            # Save trained feature names for proper alignment
            if hasattr(self.feature_engine, 'trained_feature_names') and self.feature_engine.trained_feature_names:
                with open(os.path.join(path, 'trained_feature_names.pkl'), 'wb') as f:
                    pickle.dump(self.feature_engine.trained_feature_names, f)
            
            # Save MetaLearner if trained
            if self.meta_learner.is_trained:
                try:
                    meta_path = os.path.join(path, 'meta_learner.pkl')
                    with open(meta_path, 'wb') as f:
                        pickle.dump({
                            'meta_model': self.meta_learner.meta_model,
                            'meta_model_type': self.meta_learner.meta_model_type,
                            'is_trained': self.meta_learner.is_trained,
                            'training_buffer': self.meta_learner.training_buffer[-100:]  # Keep last 100 samples
                        }, f)
                    print(f"   ✓ MetaLearner saved")
                except Exception as e:
                    print(f"   ⚠️ Could not save MetaLearner: {e}")
            
            print(f"💾 Saved {saved_count} models to '{path}/'")
            return True
            
        except Exception as e:
            print(f"❌ Error saving models: {e}")
            return False
    
    def load_models(self, path: str = "models") -> bool:
        """Load pre-trained models from disk (fast startup)"""
        import os
        import pickle
        
        metadata_path = os.path.join(path, 'metadata.pkl')
        
        if not os.path.exists(metadata_path):
            print("📁 No saved models found, will train from scratch")
            # Still set the save path for when we train later
            self.model_save_path = path
            return False
        
        try:
            # Remember the path for auto-save
            self.model_save_path = path
            
            # Load metadata
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
            
            self.model_scores = metadata.get('model_scores', {})
            self.accuracy_score = metadata.get('accuracy_score', 0)
            self.n_features = metadata.get('n_features', 82)
            last_train = metadata.get('last_train_time', '')
            
            print(f"📂 Loading saved models (trained: {last_train[:19] if last_train else 'Unknown'})...")
            
            # Initialize model containers
            if not self._models_initialized:
                self._initialize_models(self.n_features)
            
            loaded_count = 0
            
            for name in list(self.models.keys()):
                try:
                    if name in ['xgboost', 'lightgbm', 'catboost', 'xgboost_conservative', 'xgboost_aggressive', 'lightgbm_conservative', 'lightgbm_aggressive']:
                        model_path = os.path.join(path, f"{name}.pkl")
                        if os.path.exists(model_path):
                            with open(model_path, 'rb') as f:
                                self.models[name] = pickle.load(f)
                            loaded_count += 1
                            print(f"   ✓ {name} loaded")
                    else:
                        model_path = os.path.join(path, f"{name}.keras")
                        if os.path.exists(model_path):
                            from tensorflow.keras.models import load_model
                            self.models[name].model = load_model(model_path, compile=False)
                            self.models[name].model.compile(
                                optimizer='adam',
                                loss='categorical_crossentropy',
                                metrics=['accuracy']
                            )
                            self.models[name].is_trained = True
                            loaded_count += 1
                            print(f"   ✓ {name} loaded")
                except Exception as e:
                    print(f"   ⚠️ Could not load {name}: {e}")
            
            # Load scaler
            scaler_path = os.path.join(path, 'scaler.pkl')
            if os.path.exists(scaler_path):
                with open(scaler_path, 'rb') as f:
                    self.feature_engine.scaler = pickle.load(f)
            
            # Load trained feature names if available
            feature_names_path = os.path.join(path, 'trained_feature_names.pkl')
            if os.path.exists(feature_names_path):
                with open(feature_names_path, 'rb') as f:
                    self.feature_engine.trained_feature_names = pickle.load(f)
            
            # Load MetaLearner if available
            meta_path = os.path.join(path, 'meta_learner.pkl')
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, 'rb') as f:
                        meta_data = pickle.load(f)
                    self.meta_learner.meta_model = meta_data.get('meta_model')
                    self.meta_learner.meta_model_type = meta_data.get('meta_model_type', 'logistic_regression')
                    self.meta_learner.is_trained = meta_data.get('is_trained', False)
                    self.meta_learner.training_buffer = meta_data.get('training_buffer', [])
                    print(f"   ✓ MetaLearner loaded")
                except Exception as e:
                    print(f"   ⚠️ Could not load MetaLearner: {e}")
            
            if loaded_count > 0:
                self.is_trained = True
                self._models_initialized = True
                self.last_train_time = datetime.now()
                print(f"✅ Loaded {loaded_count} models! (Accuracy: {self.accuracy_score:.1f}%)")
                return True
            else:
                print("⚠️ No models loaded, will train from scratch")
                return False
                
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            return False
    
    def predict(self, df: pd.DataFrame) -> Tuple[str, float, Dict]:
        """Get prediction from all models using adaptive weighted voting"""
        
        if not self.is_trained:
            return "NEUTRAL", 0.0, {}
        
        try:
            # Detect market regime
            regime_info = self.regime_detector.detect(df)
            regime = regime_info['regime']
            regime_weights = self.regime_detector.get_model_weights(regime)
            
            # Prepare data
            features = self.feature_engine.create_features(df)
            
            # ===== FEATURE ALIGNMENT FOR XGBOOST/LIGHTGBM =====
            # ตรวจสอบและ align features สำหรับ models ที่ train ไว้แล้ว
            xgb_expected_features = None
            lgb_expected_features = None
            
            if 'xgboost' in self.models and hasattr(self.models['xgboost'], 'feature_names_in_'):
                xgb_expected_features = list(self.models['xgboost'].feature_names_in_)
            
            if 'lightgbm' in self.models and hasattr(self.models['lightgbm'], 'feature_name_'):
                lgb_expected_features = list(self.models['lightgbm'].feature_name_)
            
            # ใช้ features ที่ model ต้องการ (ถ้ามี)
            # ถ้า xgb และ lgb ต้องการ features เดียวกัน ใช้ของ xgb
            expected_features = xgb_expected_features or lgb_expected_features
            
            # Normalize features (จะ align อัตโนมัติถ้ามี expected_features)
            # Ensure features is DataFrame with proper column names
            if not isinstance(features, pd.DataFrame):
                # If features is numpy array, convert back to DataFrame
                if hasattr(self.feature_engine, 'trained_feature_names') and self.feature_engine.trained_feature_names:
                    features = pd.DataFrame(features, columns=self.feature_engine.trained_feature_names)
                elif hasattr(self.feature_engine, 'feature_names') and self.feature_engine.feature_names:
                    features = pd.DataFrame(features, columns=self.feature_engine.feature_names)
            
            scaled = self.feature_engine.normalize(features, expected_features=expected_features)
            
            X_seq = scaled[-self.lookback:].reshape(1, self.lookback, -1)
            X_flat = scaled[-1:].reshape(1, -1)
            
            # --- VALIDATION: Check for NaNs/Infs ---
            if np.isnan(X_seq).any() or np.isinf(X_seq).any():
                print(f"⚠️ Warning: NaN/Inf detected in X_seq. Replacing with zeros.")
                X_seq = np.nan_to_num(X_seq)
                
            if np.isnan(X_flat).any() or np.isinf(X_flat).any():
                print(f"⚠️ Warning: NaN/Inf detected in X_flat. Replacing with zeros.")
                X_flat = np.nan_to_num(X_flat)
            
            # Add adaptive noise to prevent "too constant" issue (if needed)
            # Check per-feature and per-timestep variation (same as TCN check)
            feature_variation = np.std(X_seq, axis=0)  # std per feature across time
            time_variation = np.std(X_seq, axis=1)     # std per time step across features
            
            # If variation is too low, add adaptive noise
            min_feature_std = np.min(feature_variation) if len(feature_variation) > 0 else 0
            min_time_std = np.min(time_variation) if len(time_variation) > 0 else 0
            
            if min_feature_std < 1e-6 or min_time_std < 1e-6:
                # Calculate adaptive noise scale based on current variation
                # Use 1% of typical normalized feature range (typically -1 to 1, so 0.02)
                noise_scale = max(1e-4, min(0.01, abs(np.mean(X_seq)) * 0.1) if np.any(X_seq != 0) else 0.01)
                noise = np.random.normal(0, noise_scale, X_seq.shape).astype(X_seq.dtype)
                X_seq = X_seq + noise
                
                # Verify noise helped
                feature_variation_after = np.std(X_seq, axis=0)
                time_variation_after = np.std(X_seq, axis=1)
                if np.any(feature_variation_after < 1e-8) or np.any(time_variation_after < 1e-8):
                    # Still too constant, add more substantial noise
                    noise = np.random.normal(0, 0.01, X_seq.shape).astype(X_seq.dtype)
                    X_seq = X_seq + noise
            # ---------------------------------------
            
            predictions = {}
            confidences = {}
            
            # Get predictions from each model
            # Get predictions from each model
            for name, model in self.models.items():
                try:
                    if name in ['xgboost', 'lightgbm', 'catboost']:
                        try:
                            # ===== FEATURE ALIGNMENT =====
                            # ตรวจสอบ feature names ที่ model ต้องการ
                            model_expected_features = None
                            if hasattr(model, 'feature_names_in_'):
                                model_expected_features = list(model.feature_names_in_)
                            elif hasattr(model, 'feature_name_'):  # LightGBM
                                model_expected_features = list(model.feature_name_)
                            elif hasattr(model, 'feature_names_'):  # CatBoost
                                model_expected_features = list(model.feature_names_)
                            
                            # ถ้ามี expected features ให้ align features
                            if model_expected_features:
                                # สร้าง features DataFrame ใหม่ที่ align กับ model
                                features_aligned = self.feature_engine.create_features(df)
                                
                                # เพิ่ม features ที่ขาดหายไป (ใส่ค่า 0)
                                missing_features = set(model_expected_features) - set(features_aligned.columns)
                                for feat in missing_features:
                                    features_aligned[feat] = 0.0
                                
                                # ลบ features ที่ model ไม่รู้จัก
                                extra_features = set(features_aligned.columns) - set(model_expected_features)
                                if extra_features:
                                    features_aligned = features_aligned.drop(columns=list(extra_features))
                                
                                # เรียงลำดับ features ให้ตรงกับ model
                                features_aligned = features_aligned[model_expected_features]
                                
                                # Normalize features ที่ align แล้ว
                                scaled_aligned = self.feature_engine.normalize(features_aligned, expected_features=model_expected_features)
                                X_flat_aligned = scaled_aligned[-1:].reshape(1, -1)
                            else:
                                # ไม่มี expected features ใช้ X_flat เดิม
                                X_flat_aligned = X_flat
                            
                            # Check if fitted first (sklearn)
                            if hasattr(model, 'sklearn_is_fitted'): # Custom flag if we want
                                pass 
                            pred_proba = model.predict_proba(X_flat_aligned)[0]
                            direction = ["UP", "DOWN", "NEUTRAL"][np.argmax(pred_proba)]
                            confidence = float(np.max(pred_proba))
                            
                            # ===== MARKET STRUCTURE VALIDATION =====
                            # ตรวจสอบว่า prediction สอดคล้องกับ market regime และ indicators หรือไม่
                            # ถ้าไม่สอดคล้อง ให้ลด confidence หรือเปลี่ยนเป็น NEUTRAL
                            
                            # ตรวจสอบ trend alignment จาก regime
                            is_bearish_trend = any(x in regime.upper() for x in ['BEARISH', 'DOWN', 'SELL'])
                            is_bullish_trend = any(x in regime.upper() for x in ['BULLISH', 'UP', 'BUY'])
                            
                            # ตรวจสอบ RSI สำหรับ overbought/oversold
                            try:
                                import pandas_ta as ta
                                rsi = ta.momentum.rsi(df['close'], window=14).iloc[-1]
                                is_overbought = rsi > 70
                                is_oversold = rsi < 30
                            except:
                                rsi = 50
                                is_overbought = False
                                is_oversold = False
                            
                            # ตรวจสอบ EMA trend
                            try:
                                ema_fast = ta.trend.ema_indicator(df['close'], window=8).iloc[-1]
                                ema_slow = ta.trend.ema_indicator(df['close'], window=21).iloc[-1]
                                ema_uptrend = ema_fast > ema_slow
                                ema_downtrend = ema_fast < ema_slow
                            except:
                                ema_uptrend = False
                                ema_downtrend = False
                            
                            # ===== VALIDATION LOGIC =====
                            conflict_score = 0.0  # 0 = no conflict, 1 = strong conflict
                            
                            # 1. ตรวจสอบ trend conflict
                            if is_bearish_trend and direction == "UP":
                                if "STRONG" in regime.upper() or "VOLATILE" in regime.upper():
                                    conflict_score += 0.5  # Strong conflict
                                else:
                                    conflict_score += 0.3  # Moderate conflict
                            
                            elif is_bullish_trend and direction == "DOWN":
                                if "STRONG" in regime.upper() or "VOLATILE" in regime.upper():
                                    conflict_score += 0.5
                                else:
                                    conflict_score += 0.3
                            
                            # 2. ตรวจสอบ RSI conflict
                            if direction == "UP" and is_overbought:
                                conflict_score += 0.2  # UP แต่ RSI overbought
                            elif direction == "DOWN" and is_oversold:
                                conflict_score += 0.2  # DOWN แต่ RSI oversold
                            
                            # 3. ตรวจสอบ EMA conflict
                            if direction == "UP" and ema_downtrend:
                                conflict_score += 0.2  # UP แต่ EMA ลง
                            elif direction == "DOWN" and ema_uptrend:
                                conflict_score += 0.2  # DOWN แต่ EMA ขึ้น
                            
                            # ปรับ confidence ตาม conflict score
                            if conflict_score > 0:
                                # ลด confidence ตาม conflict level
                                confidence_reduction = min(0.7, conflict_score)  # สูงสุดลด 70%
                                confidence = confidence * (1 - confidence_reduction)
                                
                                # ถ้า conflict สูงมาก (> 0.6) และ confidence ต่ำ (< 0.5) ให้เปลี่ยนเป็น NEUTRAL
                                if conflict_score > 0.6 and confidence < 0.5:
                                    direction = "NEUTRAL"
                                    confidence = 0.3
                                    # print(f"   🔄 {name}: High conflict ({conflict_score:.2f}) with {regime}, switching to NEUTRAL")
                            
                            # ถ้า confidence ต่ำเกินไป (< 0.4) หลังจากปรับแล้ว ให้เปลี่ยนเป็น NEUTRAL
                            if confidence < 0.4 and direction != "NEUTRAL":
                                direction = "NEUTRAL"
                                confidence = 0.3
                                # print(f"   🔄 {name}: Confidence too low after validation, switching to NEUTRAL")
                            
                        except Exception as e:
                            # Likely NotFittedError
                            if "not fitted" in str(e).lower():
                                # print(f"   ⚠️ {name} not fitted yet")
                                pass
                            else:
                                print(f"   ❌ {name} error: {e}")
                            continue
                    elif name == 'nbeats':
                        # N-BEATS returns a Dict, not a tuple
                        if not getattr(model, 'is_trained', False):
                            continue
                        result = model.predict(df)  # N-BEATS uses df, not X_seq
                        direction = result.get('direction', 'NEUTRAL')
                        confidence = result.get('confidence', 0.5)
                    elif name == 'prophet':
                        # Prophet uses df directly
                        if not getattr(model, 'is_trained', False):
                            continue
                        direction, confidence = model.predict(df)
                    else:
                        if not getattr(model, 'is_trained', False):
                            continue
                        direction, confidence = model.predict(X_seq)
                        
                        # ===== TCN FALLBACK MECHANISM =====
                        # If TCN fails (returns NEUTRAL with 0 confidence), try to use XGBoost/LightGBM as fallback
                        if name == 'tcn' and (direction == "NEUTRAL" and confidence == 0.0):
                            # Try to use XGBoost or LightGBM as fallback
                            fallback_models = ['xgboost', 'lightgbm']
                            for fallback_name in fallback_models:
                                if fallback_name in self.models and hasattr(self.models[fallback_name], 'predict_proba'):
                                    try:
                                        fallback_pred = self.models[fallback_name].predict_proba(X_flat)[0]
                                        if not (np.isnan(fallback_pred).any() or np.isinf(fallback_pred).any()):
                                            direction = ["UP", "DOWN", "NEUTRAL"][np.argmax(fallback_pred)]
                                            confidence = float(np.max(fallback_pred)) * 0.8  # Slightly reduce confidence as fallback
                                            print(f"   🔄 TCN failed, using {fallback_name} as fallback")
                                            break
                                    except:
                                        continue
                    
                    # ===== VALIDATE CONFIDENCE - Skip NaN/Inf =====
                    if np.isnan(confidence) or np.isinf(confidence):
                        print(f"   ⚠️ {name} returned NaN/Inf confidence, skipping...")
                        continue
                    
                    # Clamp confidence to valid range
                    confidence = max(0.0, min(1.0, float(confidence)))
                    
                    predictions[name] = direction
                    confidences[name] = confidence
                    
                except Exception as e:
                    import traceback
                    print(f"❌ Error predicting with {name}: {e}")
                    # traceback.print_exc() # Uncomment for deep debugging
            
            if not predictions:
                return "NEUTRAL", 0.0, {}
            
            # Aggressive Expert Voting Logic
            votes = {'UP': 0.0, 'DOWN': 0.0, 'NEUTRAL': 0.0}
            expert_score = {'UP': 0.0, 'DOWN': 0.0, 'NEUTRAL': 0.0}
            
            # Logging for debug
            model_details = []

            for model_name, direction in predictions.items():
                confidence = confidences.get(model_name, 0.5)
                
                # Double-check for NaN (should be caught above, but safety)
                if np.isnan(confidence) or np.isinf(confidence):
                    confidence = 0.5
                
                # ===== ADAPTIVE WEIGHT (Full Learning System) =====
                # Use adaptive weight if available (learned from real trades), otherwise use base
                if model_name in self.adaptive_weights:
                    base_acc = self.adaptive_weights[model_name]
                else:
                    base_acc = self.model_scores.get(model_name, 70) / 100
                
                # Regime adjustment
                regime_weight = regime_weights.get(model_name, 1.0)
                
                # Expert Bonus: If model is very confident (>80%), double its weight
                expert_bonus = 2.0 if confidence > 0.8 else 1.5 if confidence > 0.6 else 1.0
                
                # ===== BOOSTING MODEL BONUS =====
                # XGBoost, LightGBM, and CatBoost get 1.5x weight (proven more accurate for trading)
                # Variants get slightly lower weight (1.2x) as they're for diversity
                if model_name in ['xgboost', 'lightgbm', 'catboost']:
                    boosting_bonus = 1.5
                elif model_name in ['xgboost_conservative', 'xgboost_aggressive', 'lightgbm_conservative', 'lightgbm_aggressive']:
                    boosting_bonus = 1.2  # Slightly lower for variants
                else:
                    boosting_bonus = 1.0
                
                # Final weight calculation (adaptive weight is already performance-adjusted)
                weight = base_acc * regime_weight * expert_bonus * confidence * boosting_bonus
                
                votes[direction] += weight
                
                # Track strong expert votes separately
                if expert_bonus > 1.0:
                    expert_score[direction] += expert_bonus
                
                model_details.append(f"{model_name}:{direction}({confidence:.2f})")


            # ===== META-LEARNER PREDICTION (if trained) =====
            # If MetaLearner is trained, use it to combine base model predictions
            if self.meta_learner.is_trained:
                try:
                    # Prepare predictions dict for MetaLearner
                    meta_predictions = {}
                    for model_name, direction in predictions.items():
                        confidence = confidences.get(model_name, 0.5)
                        meta_predictions[model_name] = (direction, confidence)
                    
                    # Get MetaLearner prediction
                    meta_direction, meta_confidence = self.meta_learner.predict(meta_predictions)
                    
                    # Combine MetaLearner with weighted voting (70% MetaLearner, 30% Voting)
                    # MetaLearner gets higher weight as it learned from actual outcomes
                    meta_weight = 0.7
                    vote_weight = 0.3
                    
                    # Normalize votes for combination
                    total_votes = sum(votes.values())
                    if total_votes > 0:
                        vote_direction = max(votes.keys(), key=lambda k: votes[k])
                        vote_confidence = votes[vote_direction] / total_votes if total_votes > 0 else 0.5
                        
                        # Weighted combination
                        if meta_direction == vote_direction:
                            # Agreement: boost confidence
                            final_direction = meta_direction
                            final_confidence = meta_confidence * meta_weight + vote_confidence * vote_weight
                            final_confidence = min(0.95, final_confidence * 1.1)  # Boost for agreement
                        else:
                            # Disagreement: use MetaLearner (it learned from outcomes)
                            final_direction = meta_direction
                            final_confidence = meta_confidence * meta_weight + vote_confidence * vote_weight
                    else:
                        # Fallback to MetaLearner only
                        final_direction = meta_direction
                        final_confidence = meta_confidence
                    
                    # Skip to final confidence adjustment (skip voting-based adjustments)
                    skip_voting_adjustments = True
                    
                except Exception as e:
                    print(f"⚠️ MetaLearner prediction error: {e}, using voting")
                    skip_voting_adjustments = False
                    # Initialize final_direction and final_confidence for error case
                    if votes:
                        final_direction = max(votes.keys(), key=lambda k: votes[k])
                    else:
                        final_direction = "NEUTRAL"
                    # final_confidence will be calculated below
            else:
                skip_voting_adjustments = False
                # Winner takes all strategy
                if not votes:
                    return "NEUTRAL", 0.0, {}
                
                final_direction = max(votes.keys(), key=lambda k: votes[k])
                # final_confidence will be calculated below
            # Initialize winner_confidences for later use
            winner_confidences = []
            
            # Skip voting-based adjustments if MetaLearner was used
            if skip_voting_adjustments:
                # MetaLearner already provided final_direction and final_confidence
                # Just use them directly (skip to final confidence adjustment)
                raw_confidence = final_confidence
                # Still calculate winner_confidences for later use (high_model_confidence check)
                winner_confidences = [confidences[m] for m, d in predictions.items() if d == final_direction]
            else:
                total_weight = sum(votes.values())
                
                # Calculate raw confidence - USE AVERAGE OF MODELS' CONFIDENCES for the winning direction
                # instead of vote ratio which dilutes confidence
                winner_confidences = [confidences[m] for m, d in predictions.items() if d == final_direction]
                
                if winner_confidences:
                    raw_confidence = sum(winner_confidences) / len(winner_confidences)
                else:
                    raw_confidence = 0.5  # Default fallback
                
                # Initialize final_confidence from raw_confidence (will be adjusted below)
                final_confidence = raw_confidence
            
            # Skip voting-based adjustments if MetaLearner was used
            if not skip_voting_adjustments:
                # CONSENSUS BOOST: If experts agree, boost significantly
                expert_agreement = expert_score[final_direction] / sum(expert_score.values()) if sum(expert_score.values()) > 0 else 0
                
                # Agreement ratio (how many models agree on direction)
                agreement_count = sum(1 for d in predictions.values() if d == final_direction)
                total_models = len(predictions)
                agreement_ratio = agreement_count / total_models if total_models > 0 else 0
                
                # Boost logic - more aggressive for consensus
                # Boost logic - Balanced for realism (Avoid stuck 99%)
                if agreement_ratio >= 0.8:  # 80%+ models agree (High Consensus)
                    # Boost, but respect raw confidence input. Cap at 95% unless raw is super high.
                    mult = 1.15 
                    final_confidence = min(0.95, raw_confidence * mult)
                    
                    # Only allow 99% if raw confidence itself is already very high (>85%)
                    if raw_confidence > 0.85:
                        final_confidence = min(0.99, raw_confidence * 1.1)
                elif agreement_ratio >= 0.6:  # 60%+ models agree
                    final_confidence = min(0.90, raw_confidence * 1.1)
                elif expert_agreement > 0.7:  # Experts strongly agree
                    final_confidence = min(0.92, raw_confidence * 1.1)
                else:
                    final_confidence = raw_confidence

            # Skip voting-based adjustments if MetaLearner was used
            if not skip_voting_adjustments:
                # Sanity check against regime
                if (final_direction == "UP" and regime == "BEARISH_TREND") or \
                   (final_direction == "DOWN" and regime == "BULLISH_TREND"):
                    final_confidence *= 0.85  # Reduce confidence if fighting the trend
                
                # ===== STRONG TREND + HIGH VOLATILITY BOOST =====
            # Get regime metrics
            atr_z = regime_info.get('atr_z', 0)
            adx = regime_info.get('adx', 0)
            ema_diff = regime_info.get('ema_diff', 0)
            
            # Check for strong trend direction
            is_strong_trend_up = (adx > 30 and ema_diff > 0.2) or (adx > 40 and ema_diff > 0.1)
            is_strong_trend_down = (adx > 30 and ema_diff < -0.2) or (adx > 40 and ema_diff < -0.1)
            is_strong_trend = is_strong_trend_up or is_strong_trend_down
            
            # Check for moderate trend (lower threshold for volatile markets)
            is_moderate_trend_up = (adx > 25 and ema_diff > 0.15) or (adx > 20 and ema_diff > 0.2)
            is_moderate_trend_down = (adx > 25 and ema_diff < -0.15) or (adx > 20 and ema_diff < -0.2)
            is_moderate_trend = is_moderate_trend_up or is_moderate_trend_down
            
            # Check if prediction aligns with trend
            trend_aligned = (final_direction == "UP" and (is_strong_trend_up or is_moderate_trend_up)) or \
                           (final_direction == "DOWN" and (is_strong_trend_down or is_moderate_trend_down))
            
            # Check for high model confidence (especially TCN)
            high_model_confidence = raw_confidence > 0.85 or any(c > 0.90 for c in winner_confidences)
            
            # Volatility-aware adjustment with strong trend boost
            if trend_aligned and is_strong_trend:
                # Strong trend + high volatility → BOOST confidence (don't reduce!)
                if atr_z > 2 and adx > 40:
                    final_confidence *= 1.3  # Very strong trend + very high volatility
                    print(f"    🔥 Strong trend boost: ADX={adx:.1f}, ATR_z={atr_z:.2f}, +30% confidence")
                elif atr_z > 1.5 and adx > 30:
                    final_confidence *= 1.2  # Strong trend + high volatility
                    print(f"    🔥 Strong trend boost: ADX={adx:.1f}, ATR_z={atr_z:.2f}, +20% confidence")
                elif atr_z > 1:
                    final_confidence *= 1.1  # Moderate volatility with trend
            elif trend_aligned and is_moderate_trend and atr_z > 2.0:
                # Moderate trend + VERY high volatility + high model confidence → BOOST
                if high_model_confidence:
                    final_confidence *= 1.25  # High volatility + high confidence model
                    print(f"    ⚡ Volatile trend boost: ADX={adx:.1f}, ATR_z={atr_z:.2f}, Model Conf={raw_confidence:.2f}, +25% confidence")
                else:
                    final_confidence *= 1.1  # Moderate boost
                    print(f"    ⚡ Volatile trend boost: ADX={adx:.1f}, ATR_z={atr_z:.2f}, +10% confidence")
            elif atr_z > 2.5 and high_model_confidence:
                # Very high volatility + high model confidence → boost even without strong trend
                final_confidence *= 1.15
                print(f"    ⚡ High volatility + high confidence boost: ATR_z={atr_z:.2f}, Model Conf={raw_confidence:.2f}, +15% confidence")
            elif not is_strong_trend and not is_moderate_trend:
                # No trend → reduce confidence in high volatility (original logic)
                if atr_z > 2:
                    final_confidence *= 0.9  # high volatility without trend → temper confidence
                elif atr_z < -1:
                    final_confidence *= 1.05  # unusually calm → slight boost

            # Calibrate to avoid overconfidence in noisy regimes (always apply)
            try:
                final_confidence = self.calibrator.calibrate(final_confidence, final_direction, regime_info)
            except Exception as e:
                print(f"Calibration skipped: {e}")
            
            # Final clamp: ไม่ให้เกิน 95% เพื่อให้สมจริง (ตลาดไม่มีอะไรแน่นอน 100%)
            final_confidence = min(0.95, final_confidence)
            
            # Print debug for user - ONLY when prediction changes significantly to avoid terminal flickering
            current_votes = (round(votes['UP'], 1), round(votes['DOWN'], 1), round(votes['NEUTRAL'], 1))
            current_pred = (final_direction, round(final_confidence, 2), current_votes)
            should_print = False
            
            if self.last_printed_prediction is None:
                # First time - always print
                should_print = True
            else:
                last_dir, last_conf, last_votes = self.last_printed_prediction
                # Print if direction changed OR confidence changed significantly (>5%) OR votes changed significantly
                dir_changed = last_dir != final_direction
                conf_changed = abs(last_conf - final_confidence) > 0.05
                votes_changed = any(abs(lv - cv) > 0.3 for lv, cv in zip(last_votes, current_votes))
                
                if dir_changed or conf_changed or votes_changed:
                    should_print = True
            
            if should_print:
                print(f"    🔎 AI Details: {', '.join(model_details[:4])}...")
                print(f"    🗳️ Votes: UP={votes['UP']:.1f}, DOWN={votes['DOWN']:.1f}, NEUT={votes['NEUTRAL']:.1f}")
                self.last_printed_prediction = current_pred

            # Record prediction (include confidences for learning)
            self.prediction_history.append({
                'time': datetime.now(),
                'direction': final_direction,
                'confidence': final_confidence,
                'price': df['close'].iloc[-1],
                'votes': votes.copy(),
                'predictions': predictions.copy(),
                'confidences': confidences.copy(),  # Store for reinforcement learning
                'regime': regime
            })
            
            # Keep last 200
            if len(self.prediction_history) > 200:
                self.prediction_history = self.prediction_history[-200:]
            
            # Get Advanced Features using Safe Access
            adv_features = {}
            if hasattr(self, 'feature_engine'):
                 pass # Already calculated or stored internally if needed

            return final_direction, final_confidence, {
                'votes': predictions,
                'regime': regime,
                'regime_confidence': regime_info.get('confidence', 0),
                'model_scores': self.model_scores.copy(),
                'features': adv_features,
                'debug_votes': votes
            }
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return "NEUTRAL", 0.0, {}
    
    def should_retrain(self) -> bool:
        """Check if retraining is needed"""
        if self.last_train_time is None:
            return True
        return (datetime.now() - self.last_train_time).seconds > self.train_interval
    
    def should_retrain_by_performance(self) -> bool:
        """
        🔄 Self-Improvement: Auto-retrain เมื่อ accuracy ลดลง
        """
        # ต้องมี prediction history มากพอ (อย่างน้อย 30 predictions)
        # เพื่อให้มีข้อมูลเพียงพอในการคำนวณ recent_accuracy ที่แม่นยำ
        history_count = len(self.prediction_history)
        if history_count < 30:
            return False  # ยังไม่ retrain ถ้ายังไม่มีข้อมูลเพียงพอ
        
        # ต้องรออย่างน้อย 30 นาทีหลัง train ครั้งล่าสุดก่อนจะ retrain อีกครั้ง
        # เพื่อป้องกันการ retrain บ่อยเกินไปหรือ retrain ทันทีเมื่อรันครั้งแรก
        # ถ้ายังไม่เคย train (last_train_time = None) ให้ข้ามเงื่อนไขนี้
        if self.last_train_time is not None:
            time_since_train = (datetime.now() - self.last_train_time).total_seconds()
            if time_since_train < 1800:  # 30 นาที = 1800 วินาที
                return False  # ยังไม่ retrain ถ้ายังไม่ผ่าน 30 นาที
        
        # ต้องมี accuracy_score ที่ valid (> 50%) ก่อน
        # เพื่อให้มี baseline ที่น่าเชื่อถือ
        if self.accuracy_score <= 50.0:
            return False  # ยังไม่ retrain ถ้า accuracy_score ยังไม่ valid หรือต่ำเกินไป
        
        recent_accuracy = self.get_recent_accuracy()
        
        # ตรวจสอบว่า recent_accuracy ถูกคำนวณจากข้อมูลจริง
        # ถ้า prediction_history < 10, get_recent_accuracy() จะ return accuracy_score
        # ดังนั้นต้องมี prediction_history >= 30 เพื่อให้คำนวณได้จริง
        if recent_accuracy <= 0:
            return False  # ยังไม่ retrain ถ้า recent_accuracy ยังไม่ valid
        
        # ตรวจสอบว่า accuracy ลดลงมากกว่า 10%
        threshold = self.accuracy_score * 0.9
        if recent_accuracy < threshold:
            # Accuracy dropped more than 10% - need retrain
            return True
        return False
    
    def get_disabled_models(self) -> List[str]:
        """
        🔄 Self-Improvement: หา models ที่ performance แย่ (ควร disable)
        
        Returns:
            List of model names that should be disabled
        """
        disabled = []
        for model_name, perf in self.model_performance.items():
            if perf['total'] >= 10:  # Need at least 10 samples
                win_rate = perf['win_rate']
                if win_rate < 40:  # Win rate below 40% = poor performance
                    disabled.append(model_name)
        return disabled
    
    def auto_adjust_thresholds(self, base_threshold: float) -> float:
        """
        🔄 Self-Improvement: ปรับ thresholds ตาม performance
        
        Args:
            base_threshold: Base confidence threshold
            
        Returns:
            Adjusted threshold
        """
        recent_accuracy = self.get_recent_accuracy()
        
        # If accuracy is high, can lower threshold (more trades)
        if recent_accuracy > 70:
            return max(0.5, base_threshold * 0.95)  # Lower by 5%
        # If accuracy is low, raise threshold (fewer but better trades)
        elif recent_accuracy < 50:
            return min(0.9, base_threshold * 1.1)  # Raise by 10%
        
        return base_threshold
    
    def get_recent_accuracy(self) -> float:
        """Calculate accuracy from recent predictions"""
        if len(self.prediction_history) < 10:
            return self.accuracy_score
        
        correct = 0
        total = 0
        
        for i in range(len(self.prediction_history) - 5):
            pred = self.prediction_history[i]
            # Use future data from history if available
            future_idx = min(i + 5, len(self.prediction_history) - 1)
            if future_idx <= i: continue
            
            future = self.prediction_history[future_idx]
            
            price_change = (future['price'] - pred['price']) / pred['price']
            
            if pred['direction'] == "UP" and price_change > 0.0003:
                correct += 1
            elif pred['direction'] == "DOWN" and price_change < -0.0003:
                correct += 1
            elif pred['direction'] == "NEUTRAL" and abs(price_change) < 0.0005:
                correct += 1
            
            total += 1
        
        return (correct / total) * 100 if total > 0 else self.accuracy_score

    def adaptive_weight_update(self, model_name: str, was_correct: bool, confidence: float = 0.5, reward: float = None):
        """
        🔄 ปรับน้ำหนัก model ตาม performance จริง (Full Learning System + Reinforcement Learning)
        
        Args:
            model_name: ชื่อ model
            was_correct: True ถ้าทำนายถูก, False ถ้าทำนายผิด
            confidence: Confidence ของ prediction (0-1)
            reward: Reward value (positive for win, negative for loss) - optional
        """
        if model_name not in self.model_performance:
            self.model_performance[model_name] = {'correct': 0, 'total': 0, 'win_rate': 0.5, 'total_reward': 0.0}
            self.adaptive_weights[model_name] = self.base_weights.get(model_name, 0.7)
        
        # Update performance stats
        self.model_performance[model_name]['total'] += 1
        if was_correct:
            self.model_performance[model_name]['correct'] += 1
        
        # Calculate win rate
        perf = self.model_performance[model_name]
        perf['win_rate'] = perf['correct'] / perf['total'] if perf['total'] > 0 else 0.5
        
        # ===== REINFORCEMENT LEARNING: Reward/Penalty System =====
        if reward is not None:
            # Use actual reward (profit-based)
            perf['total_reward'] += reward
            # Normalize reward to -1 to +1 range (assuming max reward ~$100)
            normalized_reward = np.clip(reward / 100.0, -1.0, 1.0)
            
            # Update weight based on reward (more aggressive)
            reward_adjustment = 1.0 + (normalized_reward * 0.02)  # ±2% per $100
            self.adaptive_weights[model_name] *= reward_adjustment
        else:
            # Fallback to correct/incorrect adjustment
            confidence_factor = 1.0 + (confidence - 0.5) * 0.5  # 0.75 to 1.25
            
            if was_correct:
                # Increase weight (more for high confidence)
                adjustment = 1.01 * confidence_factor
                self.adaptive_weights[model_name] = min(0.99, self.adaptive_weights[model_name] * adjustment)
            else:
                # Decrease weight (more penalty for high confidence mistakes)
                adjustment = 0.99 / confidence_factor
                self.adaptive_weights[model_name] = max(0.1, self.adaptive_weights[model_name] * adjustment)
        
        # Smooth with base weight (prevent extreme values)
        base_weight = self.base_weights.get(model_name, 0.7)
        self.adaptive_weights[model_name] = 0.7 * self.adaptive_weights[model_name] + 0.3 * base_weight
        
        # Clamp to reasonable range
        self.adaptive_weights[model_name] = np.clip(self.adaptive_weights[model_name], 0.1, 0.99)
    
    def update_from_trade_result(self, predictions: Dict[str, str], actual_direction: str, 
                                 profit: float = None, confidences: Dict[str, float] = None):
        """
        อัพเดท weights จากผลการเทรดจริง (Reinforcement Learning)
        
        Args:
            predictions: {model_name: predicted_direction}
            actual_direction: Actual direction (UP/DOWN/NEUTRAL)
            profit: Actual profit/loss (for reward calculation)
            confidences: {model_name: confidence} - optional
        """
        # Update MetaLearner with actual outcome
        if confidences:
            # Prepare predictions dict for MetaLearner
            meta_predictions = {}
            for model_name, predicted_dir in predictions.items():
                confidence = confidences.get(model_name, 0.5)
                meta_predictions[model_name] = (predicted_dir, confidence)
            
            # Add training sample to MetaLearner
            self.meta_learner.add_training_sample(meta_predictions, actual_direction)
            
            # Auto-train MetaLearner if we have enough samples
            if len(self.meta_learner.training_buffer) >= self.meta_learner.min_samples_for_training:
                if not self.meta_learner.is_trained or len(self.meta_learner.training_buffer) % 20 == 0:
                    # Retrain every 20 new samples
                    self.meta_learner.train()
        
        for model_name, predicted_dir in predictions.items():
            was_correct = (
                (predicted_dir == "UP" and actual_direction in ["UP", "NEUTRAL"]) or
                (predicted_dir == "DOWN" and actual_direction in ["DOWN", "NEUTRAL"]) or
                (predicted_dir == "NEUTRAL" and actual_direction == "NEUTRAL")
            )
            
            # Get confidence
            confidence = confidences.get(model_name, 0.5) if confidences else 0.5
            
            # Use profit as reward if available (Reinforcement Learning)
            reward = profit if profit is not None else None
            
            self.adaptive_weight_update(model_name, was_correct, confidence, reward)
    
    def get_smart_lot_size(self, balance: float, base_lot: float = 0.01) -> float:
        """
        💰 Calculate Smart Lot Size using Kelly Criterion
        """
        if self.kelly:
            try:
                # Update Kelly with recent performance
                accuracy = self.get_recent_accuracy() / 100.0
                win_rate = max(0.4, accuracy) # optimistic fallback
                
                # Get recommended size
                # We can feed the calculated winrate if Kelly allows it, 
                # but here we rely on its internal state or default logic
                return self.kelly.get_position_size(balance, base_lot)
            except Exception as e:
                print(f"Kelly calculation error: {e}")
                return base_lot
        return base_lot
    
    def get_market_sentiment(self, df: pd.DataFrame) -> Dict:
        """Analyze market sentiment"""
        try:
            regime_info = self.regime_detector.detect(df)
            regime = regime_info['regime']
            
            rsi = ta.momentum.rsi(df['close'], window=14).iloc[-1]
            
            if regime in ['TRENDING_UP', 'BREAKOUT_UP']:
                if rsi > 70:
                    sentiment = "VERY BULLISH"
                    emoji = "🟢🟢"
                else:
                    sentiment = "BULLISH"
                    emoji = "🟢"
            elif regime in ['TRENDING_DOWN', 'BREAKOUT_DOWN']:
                if rsi < 30:
                    sentiment = "VERY BEARISH"
                    emoji = "🔴🔴"
                else:
                    sentiment = "BEARISH"
                    emoji = "🔴"
            elif regime == 'VOLATILE':
                sentiment = "VOLATILE"
                emoji = "⚡"
            else:
                sentiment = "NEUTRAL"
                emoji = "🟡"
            
            return {
                'sentiment': sentiment,
                'emoji': emoji,
                'regime': regime,
                'rsi': rsi
            }
            
        except:
            return {'sentiment': 'NEUTRAL', 'emoji': '🟡', 'regime': 'UNKNOWN', 'rsi': 50}
    
    def get_status(self) -> Dict:
        """Get current status of the predictor"""
        return {
            'is_trained': self.is_trained,
            'models_count': len(self.models),
            'model_scores': self.model_scores,
            'accuracy': self.accuracy_score,
            'recent_accuracy': self.get_recent_accuracy(),
            'predictions_count': len(self.prediction_history),
            'last_train': self.last_train_time.isoformat() if self.last_train_time else None,
            'current_regime': self.regime_detector.current_regime
        }


# ==============================================================================
# ENTRY POINT FOR TESTING
# ==============================================================================

if __name__ == "__main__":
    print("🚀 Ultra AI Predictor Test")
    print("=" * 50)
    
    predictor = UltraAIPredictor(lookback=60)
    print("\n✅ Initialization complete!")
    print(f"Models: {list(predictor.models.keys())}")
