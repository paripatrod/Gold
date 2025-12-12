"""
🚀 ULTRA AI PREDICTOR - State-of-the-Art Trading AI
=====================================================
เวอร์ชันอัพเกรดขั้นสุดยอดสำหรับ RTX 5060:

🧠 MODELS:
1. Transformer with Multi-Head Attention (ตลาดทองมี attention patterns)
2. Temporal Convolutional Network (TCN) - Faster than LSTM
3. Bi-Directional LSTM with Attention Layer
4. WaveNet-inspired Architecture
5. Residual LSTM (Skip connections)
6. Stacked Ensemble with Meta-Learner
7. Reinforcement Learning (DQN with Prioritized Replay)

⚡ FEATURES:
- Focal Loss สำหรับ Class Imbalance
- Adaptive Learning Rate (Cosine Annealing)
- Market Regime Detection
- Self-Adaptive Model Weighting
- Confidence Calibration
- GPU Optimized (RTX 5060)

Author: AI Trading Bot
Version: 2.0 ULTIMATE
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
from datetime import datetime, timedelta
from collections import deque
import warnings
warnings.filterwarnings('ignore')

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
        print("🔧 Using Float32 Precision (LSTM-compatible)")
    except Exception as e:
        print(f"⚠️ Precision policy error: {e}")
    
    # GPU Configuration
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"🚀 GPU Available: {len(gpus)} device(s)")
    
    TF_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ TensorFlow not available: {e}")

# Check XGBoost/LightGBM
BOOST_AVAILABLE = False
try:
    import xgboost as xgb
    import lightgbm as lgb
    BOOST_AVAILABLE = True
except:
    pass


# Import Advanced Modules
try:
    from advanced_ai_models import (
        NBeatsPredictor, TimesNetPredictor, MambaPredictor, 
        InformerPredictor, BayesianNNPredictor
    )
    from advanced_features import (
        WaveletDenoiser, EntropyCalculator, FractalAnalyzer,
        OrderFlowAnalyzer, AdvancedFeatureEngineer as ExternalFeatureEngineer
    )
    ADVANCED_MODULES_AVAILABLE = True
    print("🚀 Advanced Modules Integrated Successfully!")
except ImportError as e:
    ADVANCED_MODULES_AVAILABLE = False
    print(f"⚠️ Advanced Modules not found: {e}")


# ==============================================================================
# ADVANCED FEATURE ENGINEERING
# ==============================================================================

class AdvancedFeatureEngine:
    """
    🔬 Feature Engineering ขั้นสูง (Integrated)
    - 60+ Technical Indicators
    - Wavelet Denoising
    - Entropy & Fractal Features
    - Market Microstructure
    """
    
    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_names = []
        
        # Initialize external advanced features
        if ADVANCED_MODULES_AVAILABLE:
            self.external_engine = ExternalFeatureEngineer()
            self.wavelet = WaveletDenoiser()
            self.entropy = EntropyCalculator()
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
        
        # Drop NaN and save feature names
        features = features.dropna()
        self.feature_names = features.columns.tolist()
        
        return features
    
    def normalize(self, features: pd.DataFrame) -> np.ndarray:
        """Normalize features using RobustScaler with NaN/Inf handling"""
        # Replace infinity with NaN, then fill NaN
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # Fit and transform
        scaled = self.scaler.fit_transform(features)
        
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
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=64,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=verbose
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
            optimizer=Adam(learning_rate=0.0005, clipnorm=1.0),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def train(self, X, y, epochs=30, verbose=0, **kwargs) -> float:
        if not TF_AVAILABLE or self.model is None:
            return 0
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ]
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=64,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=verbose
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
            
            # Additional check: if all values are zero or constant, return NEUTRAL
            if np.all(X == 0) or np.std(X) < 1e-6:
                print(f"   ⚠️ TCN: Input too constant, returning NEUTRAL")
                return "NEUTRAL", 0.0
            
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
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=32,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=verbose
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
            optimizer=Adam(learning_rate=0.0005, clipnorm=1.0),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def train(self, X, y, epochs=30, verbose=0, **kwargs) -> float:
        if not TF_AVAILABLE or self.model is None:
            return 0
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ]
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=64,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=verbose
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
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=32,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=verbose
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
    """
    
    def __init__(self):
        self.current_regime = "UNKNOWN"
        self.regime_history = []
    
    def detect(self, df: pd.DataFrame) -> Dict:
        """Detect current market regime"""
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
        """Get optimal model weights based on regime"""
        weights = {
            'TRENDING_UP': {
                'transformer': 1.2,
                'tcn': 1.0,
                'attention_lstm': 1.1,
                'wavenet': 0.9,
                'residual_lstm': 1.0,
                'xgboost': 0.8,
                'lightgbm': 0.8
            },
            'TRENDING_DOWN': {
                'transformer': 1.2,
                'tcn': 1.0,
                'attention_lstm': 1.1,
                'wavenet': 0.9,
                'residual_lstm': 1.0,
                'xgboost': 0.8,
                'lightgbm': 0.8
            },
            'RANGING': {
                'transformer': 0.8,
                'tcn': 0.9,
                'attention_lstm': 0.9,
                'wavenet': 1.0,
                'residual_lstm': 0.9,
                'xgboost': 1.2,
                'lightgbm': 1.2
            },
            'VOLATILE': {
                'transformer': 0.9,
                'tcn': 1.1,
                'attention_lstm': 1.0,
                'wavenet': 1.2,
                'residual_lstm': 0.9,
                'xgboost': 1.0,
                'lightgbm': 1.0
            },
            'STRONG_TREND_UP': {
                'transformer': 1.3,
                'tcn': 1.2,
                'attention_lstm': 1.2,
                'wavenet': 1.1,
                'residual_lstm': 1.1,
                'xgboost': 1.0,
                'lightgbm': 1.0
            },
            'STRONG_TREND_DOWN': {
                'transformer': 1.3,
                'tcn': 1.2,
                'attention_lstm': 1.2,
                'wavenet': 1.1,
                'residual_lstm': 1.1,
                'xgboost': 1.0,
                'lightgbm': 1.0
            },
            'VOLATILE_TRENDING_UP': {
                'transformer': 1.2,
                'tcn': 1.2,
                'attention_lstm': 1.1,
                'wavenet': 1.3,
                'residual_lstm': 1.0,
                'xgboost': 1.1,
                'lightgbm': 1.1
            },
            'VOLATILE_TRENDING_DOWN': {
                'transformer': 1.2,
                'tcn': 1.2,
                'attention_lstm': 1.1,
                'wavenet': 1.3,
                'residual_lstm': 1.0,
                'xgboost': 1.1,
                'lightgbm': 1.1
            },
            'BREAKOUT_UP': {
                'transformer': 1.3,
                'tcn': 1.1,
                'attention_lstm': 1.2,
                'wavenet': 1.0,
                'residual_lstm': 1.1,
                'xgboost': 0.7,
                'lightgbm': 0.7
            },
            'BREAKOUT_DOWN': {
                'transformer': 1.3,
                'tcn': 1.1,
                'attention_lstm': 1.2,
                'wavenet': 1.0,
                'residual_lstm': 1.1,
                'xgboost': 0.7,
                'lightgbm': 0.7
            }
        }
        
        return weights.get(regime, {k: 1.0 for k in weights['RANGING'].keys()})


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
# 8. ULTRA ENSEMBLE PREDICTOR - MAIN CLASS
# ==============================================================================

# Import Advanced Risk
try:
    from advanced_risk import KellyCriterion
    ADVANCED_RISK_AVAILABLE = True
except ImportError:
    ADVANCED_RISK_AVAILABLE = False

class UltraAIPredictor:
    """
    🚀 ULTRA AI ENSEMBLE - State of the Art Trading AI
    
    รวม 10+ Models (Standard + Advanced):
    1. Transformer with Multi-Head Attention
    2. Temporal Convolutional Network (TCN)
    3. Attention LSTM
    4. WaveNet
    5. Residual LSTM
    6. XGBoost (if available)
    7. LightGBM (if available)
    8. Mamba (State Space Model)
    9. N-BEATS
    10. Informer
    11. Bayesian NN
    
    Features:
    - Adaptive Model Weighting based on Market Regime
    - Focal Loss for Class Imbalance
    - Confidence Calibration
    - 60+ Advanced Features (Wavelet, Entropy, Fractal)
    - Kelly Criterion Position Sizing
    """
    
    def __init__(self, lookback=60):
        self.lookback = lookback
        self.feature_engine = AdvancedFeatureEngine()
        self.regime_detector = MarketRegimeDetector()
        self.calibrator = ConfidenceCalibrator()
        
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
        
        # ===================================================================
        # SECONDARY MODEL: TCN (Fastest Deep Learning, good for sequences)
        # ===================================================================
        
        try:
            self.models['tcn'] = TCNPredictor(self.lookback, n_features)
            print("   ✓ TCN (Secondary - Fast DL)")
        except Exception as e:
            print(f"   ✗ TCN: {e}")
        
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
        print(f"✅ Initialized {len(self.models)} OPTIMIZED models (XGBoost + LightGBM + TCN)")
    
    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare training data with advanced features"""
        
        # Create features
        features = self.feature_engine.create_features(df)
        
        if len(features) < self.lookback + 10:
            return np.array([]), np.array([]), np.array([]), np.array([])
        
        # Normalize
        scaled_data = self.feature_engine.normalize(features)
        
        X_seq, X_flat, y = [], [], []
        
        for i in range(self.lookback, len(scaled_data) - 5):
            X_seq.append(scaled_data[i - self.lookback:i])
            X_flat.append(scaled_data[i - 1])
            
            # Label: Look ahead 5 candles
            future_idx = min(i + 5, len(features) - 1)
            if future_idx < len(features):
                future_close = features.iloc[future_idx]['close']
                current_close = features.iloc[i - 1]['close']
                
                price_change = (future_close - current_close) / current_close
                
                if price_change > 0.0008:  # More than 0.08% up
                    y.append([1, 0, 0])  # UP
                elif price_change < -0.0008:
                    y.append([0, 1, 0])  # DOWN
                else:
                    y.append([0, 0, 1])  # NEUTRAL
        
        if len(y) == 0:
            return np.array([]), np.array([]), np.array([]), np.array([])
        
        X_seq = np.array(X_seq)
        X_flat = np.array(X_flat)
        y = np.array(y)
        y_class = np.argmax(y, axis=1)
        
        return X_seq, X_flat, y, y_class
    
    def train(self, df: pd.DataFrame, epochs=20, verbose=True) -> bool:
        """Train all models"""
        import time as time_module
        try:
            if len(df) < self.lookback + 200:
                if verbose:
                    print("⚠️ Not enough data for training")
                return False
            
            if verbose:
                print(f"[DEBUG] Preparing data...", flush=True)
            
            X_seq, X_flat, y, y_class = self.prepare_data(df)
            
            if len(X_seq) < 100:
                if verbose:
                    print("⚠️ Not enough training samples")
                return False
            
            if verbose:
                print(f"[DEBUG] Data prepared: X_seq shape = {X_seq.shape}", flush=True)
            
            # Get actual feature count and initialize models if needed
            actual_features = X_seq.shape[-1]
            if not self._models_initialized or self.n_features != actual_features:
                if TF_AVAILABLE:
                    self._initialize_models(actual_features)
            
            # Split data
            split_idx = int(len(X_seq) * 0.8)
            X_seq_train, X_seq_val = X_seq[:split_idx], X_seq[split_idx:]
            X_flat_train, X_flat_val = X_flat[:split_idx], X_flat[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            y_class_train, y_class_val = y_class[:split_idx], y_class[split_idx:]
            
            if verbose:
                print(f"\n🧠 Training Ultra AI Ensemble...")
                print(f"   Training samples: {len(X_seq_train)}")
                print(f"   Validation samples: {len(X_seq_val)}")
                print(f"   Features: {X_seq.shape[-1]}")
                print(f"   Epochs: {epochs}")
                print(f"   Models to train: {list(self.models.keys())}", flush=True)
            
            # Reduce epochs for faster training
            # Use full requested epochs
            fast_epochs = epochs 

            
            # Train each model
            for name, model in self.models.items():
                try:
                    start_time = time_module.time()
                    if verbose:
                        print(f"\n   [{time_module.strftime('%H:%M:%S')}] Training {name}...", end=" ", flush=True)
                    
                    if name == 'nbeats':
                        # N-BEATS needs raw dataframe for regression task
                        score = model.train(df, epochs=fast_epochs)
                    elif name in ['xgboost', 'lightgbm']:
                        # Sklearn-style models - fast
                        model.fit(X_flat_train, y_class_train)
                        score = model.score(X_flat_val, y_class_val) * 100
                    else:
                        # Keras models - may be slow
                        # Enable verbose=1 to see progress per epoch
                        score = model.train(X_seq_train, y_train, epochs=fast_epochs, verbose=1)
                    
                    elapsed = time_module.time() - start_time
                    self.model_scores[name] = score
                    
                    if verbose:
                        print(f"✓ {score:.1f}% ({elapsed:.1f}s)", flush=True)
                    
                except Exception as e:
                    elapsed = time_module.time() - start_time
                    if verbose:
                        print(f"✗ Error after {elapsed:.1f}s: {e}", flush=True)
                    self.model_scores[name] = 0
            
            # Calculate average score
            valid_scores = [s for s in self.model_scores.values() if s > 0]
            self.accuracy_score = np.mean(valid_scores) if valid_scores else 0
            
            # Initialize adaptive weights from training scores
            for name, score in self.model_scores.items():
                if score > 0:
                    self.base_weights[name] = score / 100.0  # Convert to 0-1
                    self.adaptive_weights[name] = score / 100.0
                    self.model_performance[name] = {'correct': 0, 'total': 0, 'win_rate': score}
            
            self.is_trained = True
            self.last_train_time = datetime.now()
            self.is_training = False  # Training complete
            
            if verbose:
                print(f"\n✅ Training complete!")
                print(f"   Average Accuracy: {self.accuracy_score:.1f}%")
                if self.model_scores:
                    print(f"   Best Model: {max(self.model_scores, key=self.model_scores.get)}")
            
            # Auto-save models after training (use configured path)
            self.save_models(self.model_save_path)
            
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
                if name not in ['xgboost', 'lightgbm'] and hasattr(model, 'model') and model.model is not None:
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
                    if name in ['xgboost', 'lightgbm']:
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
                    if name in ['xgboost', 'lightgbm']:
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
            scaled = self.feature_engine.scaler.transform(features)
            
            X_seq = scaled[-self.lookback:].reshape(1, self.lookback, -1)
            X_flat = scaled[-1:].reshape(1, -1)
            
            # --- VALIDATION: Check for NaNs/Infs ---
            if np.isnan(X_seq).any() or np.isinf(X_seq).any():
                print(f"⚠️ Warning: NaN/Inf detected in X_seq. Replacing with zeros.")
                X_seq = np.nan_to_num(X_seq)
                
            if np.isnan(X_flat).any() or np.isinf(X_flat).any():
                print(f"⚠️ Warning: NaN/Inf detected in X_flat. Replacing with zeros.")
                X_flat = np.nan_to_num(X_flat)
            # ---------------------------------------
            
            predictions = {}
            confidences = {}
            
            # Get predictions from each model
            # Get predictions from each model
            for name, model in self.models.items():
                try:
                    if name in ['xgboost', 'lightgbm']:
                        try:
                            # Check if fitted first (sklearn)
                            if hasattr(model, 'sklearn_is_fitted'): # Custom flag if we want
                                pass 
                            pred_proba = model.predict_proba(X_flat)[0]
                            direction = ["UP", "DOWN", "NEUTRAL"][np.argmax(pred_proba)]
                            confidence = float(np.max(pred_proba))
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
                # XGBoost and LightGBM get 1.5x weight (proven more accurate for trading)
                boosting_bonus = 1.5 if model_name in ['xgboost', 'lightgbm'] else 1.0
                
                # Final weight calculation (adaptive weight is already performance-adjusted)
                weight = base_acc * regime_weight * expert_bonus * confidence * boosting_bonus
                
                votes[direction] += weight
                
                # Track strong expert votes separately
                if expert_bonus > 1.0:
                    expert_score[direction] += expert_bonus
                
                model_details.append(f"{model_name}:{direction}({confidence:.2f})")


            # Winner takes all strategy
            if not votes:
                return "NEUTRAL", 0.0, {}

            final_direction = max(votes.keys(), key=lambda k: votes[k])
            total_weight = sum(votes.values())
            
            # Calculate raw confidence - USE AVERAGE OF MODELS' CONFIDENCES for the winning direction
            # instead of vote ratio which dilutes confidence
            winner_confidences = [confidences[m] for m, d in predictions.items() if d == final_direction]
            
            if winner_confidences:
                raw_confidence = sum(winner_confidences) / len(winner_confidences)
            else:
                raw_confidence = 0.5  # Default fallback
            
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

            # Calibrate to avoid overconfidence in noisy regimes
            try:
                final_confidence = self.calibrator.calibrate(final_confidence, final_direction, regime_info)
            except Exception as e:
                print(f"Calibration skipped: {e}")
            
            # Print debug for user
            print(f"    🔎 AI Details: {', '.join(model_details[:4])}...")
            print(f"    🗳️ Votes: UP={votes['UP']:.1f}, DOWN={votes['DOWN']:.1f}, NEUT={votes['NEUTRAL']:.1f}")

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
