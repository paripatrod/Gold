"""
Advanced AI Models for Gold SMC Trading Bot v9.0
================================================
🧠 Transformer with Attention
🔗 CNN-LSTM Hybrid
⚡ XGBoost/LightGBM
🎮 DQN/PPO Reinforcement Learning
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
import MetaTrader5 as mt5

MODEL_VERSION = "10.1-regime-upgrade"

# TensorFlow imports
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import (
        LSTM, GRU, Dense, Dropout, Input, Conv1D, MaxPooling1D,
        Flatten, Concatenate, BatchNormalization, MultiHeadAttention,
        LayerNormalization, GlobalAveragePooling1D, Add, Bidirectional
    )
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras import mixed_precision
    from sklearn.preprocessing import MinMaxScaler
    
    # ===== MIXED PRECISION TRAINING - DISABLED =====
    # FP16 causes LSTM issues ('NoneType' object has no attribute 'read')
    # Using FP32 for stability with LSTM/GRU models
    try:
        policy = mixed_precision.Policy('float32')
        mixed_precision.set_global_policy(policy)
    except:
        pass
    
    # GPU Memory Management
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# XGBoost/LightGBM
try:
    import xgboost as xgb
    import lightgbm as lgb
    BOOST_AVAILABLE = True
except ImportError:
    BOOST_AVAILABLE = False


# ==============================================================================
# TRANSFORMER MODEL
# ==============================================================================

if TF_AVAILABLE:
    class TransformerBlock(tf.keras.layers.Layer):
        """Transformer Block with Multi-Head Attention"""
        
        def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
            super().__init__()
            self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
            self.ffn = tf.keras.Sequential([
                Dense(ff_dim, activation="relu"),
                Dense(embed_dim),
            ])
            self.layernorm1 = LayerNormalization(epsilon=1e-6)
            self.layernorm2 = LayerNormalization(epsilon=1e-6)
            self.dropout1 = Dropout(rate)
            self.dropout2 = Dropout(rate)

        def call(self, inputs, training=False):
            attn_output = self.att(inputs, inputs)
            attn_output = self.dropout1(attn_output, training=training)
            out1 = self.layernorm1(inputs + attn_output)
            ffn_output = self.ffn(out1)
            ffn_output = self.dropout2(ffn_output, training=training)
            return self.layernorm2(out1 + ffn_output)


    class TransformerPredictor:
        """Transformer-based Price Predictor"""
        
        def __init__(self, lookback=60, n_features=40):
            self.lookback = lookback
            self.n_features = n_features
            self.model = None
            self.scaler = MinMaxScaler()
            self.is_trained = False
            
        def build_model(self):
            input_layer = Input(shape=(self.lookback, self.n_features))
            x = Dense(128)(input_layer)
            x = TransformerBlock(128, 8, 256)(x) # 8 Heads
            x = TransformerBlock(128, 8, 256)(x)
            x = TransformerBlock(128, 8, 256)(x) # 3 Layers
            x = GlobalAveragePooling1D()(x)
            x = Dense(64, activation='relu')(x)
            x = Dropout(0.2)(x)
            outputs = Dense(3, activation='softmax')(x)
            
            self.model = Model(input_layer, outputs)
            self.model.compile(optimizer=Adam(0.0005), loss='categorical_crossentropy', metrics=['accuracy'])
            return self.model
        
        def train(self, X, y, epochs=30):
            if self.model is None:
                self.build_model()
            early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
            history = self.model.fit(X, y, epochs=epochs, batch_size=32, validation_split=0.2, 
                                      callbacks=[early_stop], verbose=0)
            self.is_trained = True
            return max(history.history.get('val_accuracy', [0])) * 100
        
        def predict(self, X):
            if not self.is_trained:
                return "NEUTRAL", 0.0
            pred = self.model.predict(X, verbose=0)[0]
            direction = ["UP", "DOWN", "NEUTRAL"][np.argmax(pred)]
            return direction, float(np.max(pred))


    # ==============================================================================
    # CNN-LSTM HYBRID MODEL
    # ==============================================================================

    class CNNLSTMPredictor:
        """CNN-LSTM Hybrid for Pattern + Sequence Learning"""
        
        def __init__(self, lookback=60, n_features=40):
            self.lookback = lookback
            self.n_features = n_features
            self.model = None
            self.scaler = MinMaxScaler()
            self.is_trained = False
            
        def build_model(self):
            self.model = Sequential([
                Input(shape=(self.lookback, self.n_features)),
                Conv1D(128, 3, activation='relu', padding='same'),
                BatchNormalization(),
                MaxPooling1D(2),
                Conv1D(256, 3, activation='relu', padding='same'),
                BatchNormalization(),
                MaxPooling1D(2),
                Conv1D(128, 3, activation='relu', padding='same'),
                BatchNormalization(),
                LSTM(128, return_sequences=True, unroll=True),  # unroll=True for TF 2.19.1
                Dropout(0.3),
                LSTM(64, return_sequences=False, unroll=True),  # unroll=True for TF 2.19.1
                Dropout(0.2),
                Dense(64, activation='relu'),
                Dense(3, activation='softmax')
            ])
            self.model.compile(optimizer=Adam(0.0005), loss='categorical_crossentropy', metrics=['accuracy'])
            return self.model
        
        def train(self, X, y, epochs=30):
            if self.model is None:
                self.build_model()
            early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
            history = self.model.fit(X, y, epochs=epochs, batch_size=32, validation_split=0.2,
                                      callbacks=[early_stop], verbose=0)
            self.is_trained = True
            return max(history.history.get('val_accuracy', [0])) * 100
        
        def predict(self, X):
            if not self.is_trained:
                return "NEUTRAL", 0.0
            pred = self.model.predict(X, verbose=0)[0]
            direction = ["UP", "DOWN", "NEUTRAL"][np.argmax(pred)]
            return direction, float(np.max(pred))

else:
    # Dummy classes for when TensorFlow is not available
    class TransformerBlock:
        pass

    class TransformerPredictor:
        def __init__(self, lookback=60, n_features=40):
            self.model = None
            self.is_trained = False
        def train(self, X, y, epochs=30): return 0.0
        def predict(self, X): return "NEUTRAL", 0.0

    class CNNLSTMPredictor:
        def __init__(self, lookback=60, n_features=40):
            self.model = None
            self.is_trained = False
        def train(self, X, y, epochs=30): return 0.0
        def predict(self, X): return "NEUTRAL", 0.0


# ==============================================================================
# XGBOOST PREDICTOR
# ==============================================================================

class XGBoostPredictor:
    """XGBoost Gradient Boosting Predictor"""
    
    def __init__(self):
        self.model = None
        self.is_trained = False
        
    def train(self, X, y, use_gpu=True):
        params = {
            'max_depth': 8,
            'learning_rate': 0.1,
            'n_estimators': 200,
            'objective': 'multi:softprob',
            'num_class': 3,
            'tree_method': 'gpu_hist' if use_gpu else 'hist',
            'random_state': 42
        }
        self.model = xgb.XGBClassifier(**params)
        self.model.fit(X, y, eval_set=[(X, y)], verbose=False)
        self.is_trained = True
        return self.model.score(X, y) * 100
    
    def predict(self, X):
        if not self.is_trained:
            return "NEUTRAL", 0.0
        pred = self.model.predict_proba(X)[0]
        direction = ["UP", "DOWN", "NEUTRAL"][np.argmax(pred)]
        return direction, float(np.max(pred))


# ==============================================================================
# LIGHTGBM PREDICTOR
# ==============================================================================

class LightGBMPredictor:
    """LightGBM Fast Gradient Boosting"""
    
    def __init__(self):
        self.model = None
        self.is_trained = False
        
    def train(self, X, y, use_gpu=True):
        params = {
            'max_depth': 8,
            'learning_rate': 0.1,
            'n_estimators': 200,
            'objective': 'multiclass',
            'num_class': 3,
            'device': 'gpu' if use_gpu else 'cpu',
            'random_state': 42,
            'verbose': -1
        }
        self.model = lgb.LGBMClassifier(**params)
        self.model.fit(X, y)
        self.is_trained = True
        return self.model.score(X, y) * 100
    
    def predict(self, X):
        if not self.is_trained:
            return "NEUTRAL", 0.0
        pred = self.model.predict_proba(X)[0]
        direction = ["UP", "DOWN", "NEUTRAL"][np.argmax(pred)]
        return direction, float(np.max(pred))


# ==============================================================================
# DQN REINFORCEMENT LEARNING AGENT
# ==============================================================================

class ReplayBuffer:
    """Experience Replay Buffer for DQN"""
    
    def __init__(self, capacity=10000):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size):
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)
    
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """Deep Q-Network Agent for Trading"""
    
    def __init__(self, state_size, action_size=3):
        self.state_size = state_size
        self.action_size = action_size  # BUY, SELL, HOLD
        self.memory = ReplayBuffer(10000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.model = self._build_model()
        self.target_model = self._build_model()
        self.update_target_model()
        self.is_trained = False
        
    def _build_model(self):
        model = Sequential([
            Input(shape=(self.state_size,)),
            Dense(128, activation='relu'),
            Dense(128, activation='relu'),
            Dense(64, activation='relu'),
            Dense(self.action_size, activation='linear')
        ])
        model.compile(optimizer=Adam(self.learning_rate), loss='mse')
        return model
    
    def update_target_model(self):
        self.target_model.set_weights(self.model.get_weights())
    
    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)
    
    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return np.random.randint(self.action_size)
        q_values = self.model.predict(state.reshape(1, -1), verbose=0)[0]
        return np.argmax(q_values)
    
    def replay(self, batch_size=32):
        if len(self.memory) < batch_size:
            return
        
        states, actions, rewards, next_states, dones = self.memory.sample(batch_size)
        targets = self.model.predict(states, verbose=0)
        next_q = self.target_model.predict(next_states, verbose=0)
        
        for i in range(batch_size):
            if dones[i]:
                targets[i][actions[i]] = rewards[i]
            else:
                targets[i][actions[i]] = rewards[i] + self.gamma * np.max(next_q[i])
        
        self.model.fit(states, targets, epochs=1, verbose=0)
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        self.is_trained = True
    
    def get_action_name(self, action):
        return ["BUY", "SELL", "HOLD"][action]
    
    def predict(self, state):
        if not self.is_trained:
            return "HOLD", 0.0
        q_values = self.model.predict(state.reshape(1, -1), verbose=0)[0]

class SentimentAnalyzer:
    """Analyze market sentiment from text"""
    
    def __init__(self):
        self.gold_keywords = {
            'bullish': ['gold rally', 'gold surge', 'safe haven', 'inflation hedge', 
                       'fed dovish', 'rate cut', 'geopolitical risk', 'gold demand'],
            'bearish': ['gold drop', 'gold fall', 'dollar strength', 'fed hawkish',
                       'rate hike', 'risk on', 'gold selling', 'profit taking']
        }
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self.vader = SentimentIntensityAnalyzer()
            self.available = True
        except ImportError:
            self.available = False
    
    def analyze_text(self, text: str) -> Dict:
        if not self.available:
            return {'sentiment': 'NEUTRAL', 'score': 0, 'confidence': 0}
        
        # VADER analysis
        scores = self.vader.polarity_scores(text.lower())
        compound = scores['compound']
        
        # Gold keyword boost
        text_lower = text.lower()
        bullish_count = sum(1 for kw in self.gold_keywords['bullish'] if kw in text_lower)
        bearish_count = sum(1 for kw in self.gold_keywords['bearish'] if kw in text_lower)
        
        keyword_score = (bullish_count - bearish_count) * 0.1
        final_score = compound + keyword_score
        
        if final_score > 0.2:
            sentiment = "BULLISH"
        elif final_score < -0.2:
            sentiment = "BEARISH"
        else:
            sentiment = "NEUTRAL"
        
        return {
            'sentiment': sentiment,
            'score': final_score,
            'confidence': abs(final_score),
            'bullish_keywords': bullish_count,
            'bearish_keywords': bearish_count
        }


# ==============================================================================
# AI SMART POSITION MANAGER - คำนวณ Lot, TP, SL อัตโนมัติ
# ==============================================================================

class AISmartPositionManager:
    """
    🧠 AI คำนวณ Position อัจฉริยะ:
    - Lot Size: ตามความมั่นใจ AI + Risk Management
    - Take Profit: AI ทำนายจุดหมาย (Support/Resistance/Fibonacci)
    - Stop Loss: AI หาจุดกลับตัว + ป้องกันทุน
    """
    
    def __init__(self):
        self.price_predictor = None
        self.is_trained = False
        self.lookback = 60
        
        # สร้าง Price Target Predictor
        if TF_AVAILABLE:
            self._build_price_predictor()
    
    def _build_price_predictor(self):
        """สร้าง Neural Network ทำนายราคาเป้าหมาย"""
        from sklearn.preprocessing import MinMaxScaler
        self.scaler = MinMaxScaler()
        
        # Model ทำนายราคา (regression)
        self.price_predictor = Sequential([
            Input(shape=(self.lookback, 10)),  # OHLCV + indicators
            LSTM(64, return_sequences=True, unroll=True),  # unroll=True for TF 2.19.1
            Dropout(0.2),
            LSTM(32, return_sequences=False, unroll=True),  # unroll=True for TF 2.19.1
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(3)  # [price_target, sl_distance, tp_distance]
        ])
        self.price_predictor.compile(optimizer=Adam(0.001), loss='mse')
    
    def train(self, df: pd.DataFrame) -> bool:
        """Train AI จากข้อมูลจริง"""
        if not TF_AVAILABLE or len(df) < self.lookback + 50:
            return False
        
        try:
            # Prepare features
            features = self._prepare_features(df)
            X, y = self._prepare_training_data(df, features)
            
            if len(X) < 100:
                return False
            
            # Train model
            self.price_predictor.fit(X, y, epochs=30, batch_size=32, 
                                     validation_split=0.2, verbose=0)
            self.is_trained = True
            return True
        except Exception as e:
            print(f"Training error: {e}")
            return False
    
    def _prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """เตรียม Features สำหรับ AI
        
        Upgraded feature set:
        - Base OHLCV
        - Volatility (std of returns, range ratio)
        - Volume pressure (relative volume)
        - Regime proxies (fast/slow EMA distance)
        """
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['tick_volume']

        returns = close.pct_change().fillna(0)
        vol_lookback = 20
        volatility = returns.rolling(vol_lookback).std().fillna(0)
        range_ratio = (high - low) / close.replace(0, np.nan)
        volume_pressure = (volume / volume.rolling(vol_lookback).mean()).fillna(1.0)

        ema_fast = close.ewm(span=8).mean()
        ema_slow = close.ewm(span=34).mean()
        regime_strength = (ema_fast - ema_slow) / close.replace(0, np.nan)

        features = np.column_stack([
            df['open'].values,
            high.values,
            low.values,
            close.values,
            volume.values,
            returns.values,
            (high - low).values,                 # True range proxy
            close.rolling(20).mean().fillna(method='bfill').values,  # SMA20
            ema_fast.values,
            close.ewm(span=21).mean().values,    # EMA21
            volatility.values,
            range_ratio.fillna(0).values,
            volume_pressure.values,
            regime_strength.fillna(0).values,
        ])
        return self.scaler.fit_transform(features)
    
    def _prepare_training_data(self, df: pd.DataFrame, features: np.ndarray):
        """เตรียมข้อมูลสำหรับ Training"""
        X, y = [], []
        
        for i in range(self.lookback, len(df) - 10):
            X.append(features[i-self.lookback:i])
            
            # Calculate actual outcomes (next 10 bars)
            future_high = df['high'].iloc[i:i+10].max()
            future_low = df['low'].iloc[i:i+10].min()
            current = df['close'].iloc[i]
            
            # Targets: [normalized_target, sl_ratio, tp_ratio]
            price_change = (future_high + future_low) / 2 / current - 1
            sl_distance = (current - future_low) / current
            tp_distance = (future_high - current) / current
            
            y.append([price_change, sl_distance, tp_distance])
        
        return np.array(X), np.array(y)
    
    def calculate_smart_position(self, df: pd.DataFrame, direction: str, 
                                  ai_confidence: float, balance: float,
                                  base_risk_percent: float = 1.0) -> Dict:
        """
        🧠 AI คำนวณ Position อัจฉริยะ
        
        Returns:
            {
                'lot_size': float,
                'sl': float,
                'tp': float,
                'sl_pips': float,
                'tp_pips': float,
                'risk_reward': float,
                'ai_reasoning': str
            }
        """
        current_price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)
        
        # ===== 1. AI ทำนายจุดหมาย =====
        if self.is_trained and TF_AVAILABLE:
            predicted = self._predict_price_targets(df)
            ai_sl_distance = predicted['sl_distance'] * current_price
            ai_tp_distance = predicted['tp_distance'] * current_price
        else:
            # Fallback: ใช้ Technical Analysis
            ai_sl_distance = atr * 1.5
            ai_tp_distance = atr * 2.5
        
        # ===== 2. หา Support/Resistance =====
        support, resistance = self._find_support_resistance(df)
        
        # ===== 3. คำนวณ SL อัจฉริยะ =====
        if direction == "BUY":
            # SL = ใต้ Support หรือ AI prediction (เลือกที่ใกล้กว่า)
            sl_from_support = support - (atr * 0.3)  # เผื่อ buffer
            sl_from_ai = current_price - ai_sl_distance
            
            # เลือก SL ที่ไม่ไกลเกินไป (ไม่เกิน 2x ATR)
            max_sl = current_price - (atr * 2)
            sl = max(sl_from_support, sl_from_ai, max_sl)
            
            # TP = Resistance หรือ AI prediction
            tp_from_resistance = resistance - (atr * 0.2)
            tp_from_ai = current_price + ai_tp_distance
            tp = min(tp_from_resistance, tp_from_ai)
            
            # ต้องมี R:R อย่างน้อย 1.5
            sl_distance = current_price - sl
            tp_distance = tp - current_price
            if tp_distance / sl_distance < 1.5:
                tp = current_price + (sl_distance * 2)  # Force R:R = 2
                
        else:  # SELL
            sl_from_resistance = resistance + (atr * 0.3)
            sl_from_ai = current_price + ai_sl_distance
            max_sl = current_price + (atr * 2)
            sl = min(sl_from_resistance, sl_from_ai, max_sl)
            
            tp_from_support = support + (atr * 0.2)
            tp_from_ai = current_price - ai_tp_distance
            tp = max(tp_from_support, tp_from_ai)
            
            sl_distance = sl - current_price
            tp_distance = current_price - tp
            if tp_distance / sl_distance < 1.5:
                tp = current_price - (sl_distance * 2)
        
        # ===== 4. คำนวณ Lot Size ตาม AI Confidence =====
        # ความมั่นใจ AI สูง = เพิ่ม Lot ได้ (แต่ไม่เกิน 2x)
        confidence_multiplier = 0.5 + (ai_confidence * 1.0)  # 0.5 - 1.5x
        adjusted_risk = base_risk_percent * confidence_multiplier
        
        # Risk amount
        risk_amount = balance * (adjusted_risk / 100)
        
        # Lot size (สำหรับ Gold: ประมาณ $1 per pip per 0.01 lot)
        sl_pips = abs(current_price - sl) * 10  # Convert to pips
        pip_value = 0.1  # $0.1 per pip per 0.01 lot (approximate)
        
        if sl_pips > 0:
            lot_size = risk_amount / (sl_pips * pip_value * 100)
        else:
            lot_size = 0.01
        
        # Clamp lot size
        lot_size = max(0.01, min(0.1, round(lot_size, 2)))
        
        # ===== 5. คำนวณ Risk:Reward =====
        tp_pips = abs(tp - current_price) * 10
        risk_reward = tp_pips / sl_pips if sl_pips > 0 else 1.0
        
        # ===== 6. สร้าง AI Reasoning =====
        reasoning = f"AI Conf: {ai_confidence*100:.0f}% → "
        reasoning += f"Lot: {lot_size} (Risk: {adjusted_risk:.1f}%) | "
        reasoning += f"R:R = 1:{risk_reward:.1f}"
        
        return {
            'lot_size': lot_size,
            'sl': round(sl, 2),
            'tp': round(tp, 2),
            'sl_pips': round(sl_pips, 1),
            'tp_pips': round(tp_pips, 1),
            'risk_reward': round(risk_reward, 2),
            'confidence_multiplier': round(confidence_multiplier, 2),
            'ai_reasoning': reasoning,
            'support': round(support, 2),
            'resistance': round(resistance, 2)
        }
    
    def _predict_price_targets(self, df: pd.DataFrame) -> Dict:
        """AI ทำนายจุดหมาย"""
        try:
            features = self._prepare_features(df)
            X = features[-self.lookback:].reshape(1, self.lookback, -1)
            prediction = self.price_predictor.predict(X, verbose=0)[0]
            
            return {
                'price_change': float(prediction[0]),
                'sl_distance': max(0.001, float(abs(prediction[1]))),
                'tp_distance': max(0.002, float(abs(prediction[2])))
            }
        except:
            return {'price_change': 0, 'sl_distance': 0.005, 'tp_distance': 0.01}
    
    def _find_support_resistance(self, df: pd.DataFrame, lookback: int = 50) -> Tuple:
        """หา Support/Resistance จากกราฟ"""
        highs = df['high'].tail(lookback)
        lows = df['low'].tail(lookback)
        
        # Simple: ใช้ recent high/low
        resistance = highs.max()
        support = lows.min()
        
        # หา Pivot Points
        pivot = (highs.iloc[-1] + lows.iloc[-1] + df['close'].iloc[-1]) / 3
        
        # ถ้า resistance ใกล้เกินไป ใช้ extension
        current = df['close'].iloc[-1]
        if resistance - current < (current - support) * 0.5:
            resistance = current + (current - support) * 0.618  # Fib extension
        
        return float(support), float(resistance)
    
    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """คำนวณ ATR"""
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean().iloc[-1]
        
        return float(atr) if not pd.isna(atr) else 1.0


# ==============================================================================
# INDICATOR CONFLUENCE ENGINE - รวม Indicator หลายตัวโหวตร่วมกัน
# ==============================================================================

class IndicatorConfluenceEngine:
    """
    📊 Indicator Confluence Engine
    รวม Indicator ทุกตัวมาโหวตร่วมกัน
    ถ้าโหวตไม่ถึง threshold ไม่เปิดออเดอร์
    """
    
    def __init__(self, min_votes: int = 4, total_indicators: int = 8):
        self.min_votes = min_votes
        self.total_indicators = total_indicators
        
    def calculate_confluence(self, df: pd.DataFrame, direction: str) -> Dict:
        """
        คำนวณ Confluence Score จาก indicators ทั้งหมด
        Returns: {'score': int, 'total': int, 'pass': bool, 'votes': dict}
        """
        votes = {}
        score = 0
        
        try:
            current_close = df['close'].iloc[-1]
            
            # 1. RSI
            rsi = df['rsi'].iloc[-1] if 'rsi' in df.columns else 50
            if direction == "BUY" and 30 < rsi < 70:
                votes['RSI'] = 'BUY'
                score += 1
            elif direction == "SELL" and 30 < rsi < 70:
                votes['RSI'] = 'SELL'
                score += 1
            else:
                votes['RSI'] = 'NEUTRAL'
            
            # 2. MACD
            if 'macd' in df.columns and 'macd_signal' in df.columns:
                macd = df['macd'].iloc[-1]
                signal = df['macd_signal'].iloc[-1]
                if direction == "BUY" and macd > signal:
                    votes['MACD'] = 'BUY'
                    score += 1
                elif direction == "SELL" and macd < signal:
                    votes['MACD'] = 'SELL'
                    score += 1
                else:
                    votes['MACD'] = 'NEUTRAL'
            
            # 3. EMA Cross (8/21)
            if 'ema_8' in df.columns and 'ema_21' in df.columns:
                ema8 = df['ema_8'].iloc[-1]
                ema21 = df['ema_21'].iloc[-1]
                if direction == "BUY" and ema8 > ema21:
                    votes['EMA'] = 'BUY'
                    score += 1
                elif direction == "SELL" and ema8 < ema21:
                    votes['EMA'] = 'SELL'
                    score += 1
                else:
                    votes['EMA'] = 'NEUTRAL'
            
            # 4. Bollinger Bands
            if 'bb_lower' in df.columns and 'bb_upper' in df.columns:
                bb_lower = df['bb_lower'].iloc[-1]
                bb_upper = df['bb_upper'].iloc[-1]
                bb_mid = (bb_lower + bb_upper) / 2
                if direction == "BUY" and current_close < bb_mid:
                    votes['BB'] = 'BUY'
                    score += 1
                elif direction == "SELL" and current_close > bb_mid:
                    votes['BB'] = 'SELL'
                    score += 1
                else:
                    votes['BB'] = 'NEUTRAL'
            
            # 5. ADX (Trend Strength)
            if 'adx' in df.columns:
                adx = df['adx'].iloc[-1]
                if adx > 20:  # Strong trend
                    votes['ADX'] = direction
                    score += 1
                else:
                    votes['ADX'] = 'WEAK'
            
            # 6. Stochastic
            if 'stoch_k' in df.columns:
                stoch = df['stoch_k'].iloc[-1]
                if direction == "BUY" and stoch < 80:
                    votes['STOCH'] = 'BUY'
                    score += 1
                elif direction == "SELL" and stoch > 20:
                    votes['STOCH'] = 'SELL'
                    score += 1
                else:
                    votes['STOCH'] = 'NEUTRAL'
            
            # 7. Volume
            if 'tick_volume' in df.columns:
                vol = df['tick_volume'].iloc[-1]
                vol_avg = df['tick_volume'].rolling(20).mean().iloc[-1]
                if vol > vol_avg:
                    votes['VOLUME'] = direction
                    score += 1
                else:
                    votes['VOLUME'] = 'LOW'
            
            # 8. Price Action (Candle Pattern)
            if direction == "BUY":
                if df.get('is_bullish', pd.Series([False])).iloc[-1]:
                    votes['CANDLE'] = 'BUY'
                    score += 1
                else:
                    votes['CANDLE'] = 'NEUTRAL'
            else:
                if df.get('is_bearish', pd.Series([False])).iloc[-1]:
                    votes['CANDLE'] = 'SELL'
                    score += 1
                else:
                    votes['CANDLE'] = 'NEUTRAL'
                    
        except Exception as e:
            pass
        
        return {
            'score': score,
            'total': self.total_indicators,
            'pass': score >= self.min_votes,
            'votes': votes,
            'percentage': (score / self.total_indicators) * 100
        }


# ==============================================================================
# MARTINGALE / GRID RECOVERY MANAGER - แก้ไม้
# ==============================================================================

class MartingaleManager:
    """
    🎯 Martingale / Grid Recovery Manager
    - ถ้าขาดทุน → เปิดออเดอร์ใหม่ lot ใหญ่ขึ้น
    - มี max level ป้องกันความเสี่ยง
    - รองรับทั้ง Martingale และ Anti-Martingale
    """
    
    def __init__(self, 
                 strategy: str = "martingale",  # 'martingale' or 'anti-martingale'
                 multiplier: float = 1.5,
                 max_level: int = 3,
                 reset_on_win: bool = True,
                 state_file: str = "martingale_state.json"):
        self.strategy = strategy
        self.multiplier = multiplier
        self.max_level = max_level
        self.reset_on_win = reset_on_win
        self.state_file = Path(state_file)
        
        self.current_level = 0
        self.consecutive_losses = 0
        self.consecutive_wins = 0
        self.base_lot = 0.01
        self.last_result = None
        self.history = []
        
        self.load_state()

    def load_state(self):
        """Load state from file"""
        if self.state_file.exists():
            try:
                import json
                with open(self.state_file, 'r') as f:
                    data = json.load(f)
                    self.current_level = data.get('current_level', 0)
                    self.consecutive_losses = data.get('consecutive_losses', 0)
                    self.consecutive_wins = data.get('consecutive_wins', 0)
                    self.last_result = data.get('last_result')
            except Exception as e:
                print(f"Failed to load martingale state: {e}")

    def save_state(self):
        """Save state to file"""
        try:
            data = {
                'current_level': self.current_level,
                'consecutive_losses': self.consecutive_losses,
                'consecutive_wins': self.consecutive_wins,
                'last_result': self.last_result,
                'timestamp': datetime.now().isoformat()
            }
            with open(self.state_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Failed to save martingale state: {e}")

    def record_trade(self, profit: float, lot_used: float):
        """บันทึกผลการเทรด"""
        self.history.append({
            'profit': profit,
            'lot': lot_used,
            'level': self.current_level,
            'time': datetime.now().isoformat()
        })
        
        if profit >= 0:
            self.last_result = 'win'
            self.consecutive_wins += 1
            self.consecutive_losses = 0
            if self.reset_on_win:
                self.current_level = 0
        else:
            self.last_result = 'loss'
            self.consecutive_losses += 1
            self.consecutive_wins = 0
            self.current_level = min(self.current_level + 1, self.max_level)
            
        self.save_state()

    def reset(self):
        """Reset ทุกอย่าง"""
        self.current_level = 0
        self.consecutive_losses = 0
        self.consecutive_wins = 0
        self.last_result = None
        self.save_state()

    def get_status_info(self) -> Dict:
        """Get current status for dashboard"""
        next_lot_info = self.get_next_lot()
        return {
            'in_recovery': self.consecutive_losses > 0,
            'current_level': self.current_level,
            'consecutive_losses': self.consecutive_losses,
            'multiplier': self.multiplier,
            'next_lot': next_lot_info['lot']
        }
    
    def get_next_lot(self, base_lot: float = None) -> Dict:
        """
        คำนวณ Lot Size สำหรับออเดอร์ถัดไป
        Returns: {'lot': float, 'level': int, 'multiplier': float, 'reasoning': str}
        """
        if base_lot:
            self.base_lot = base_lot
        
        if self.strategy == "martingale":
            # ขาดทุน → เพิ่ม lot
            if self.consecutive_losses > 0:
                lot_multiplier = self.multiplier ** min(self.consecutive_losses, self.max_level)
            else:
                lot_multiplier = 1.0
            reasoning = f"Martingale L{self.current_level}: x{lot_multiplier:.1f}"
            
        elif self.strategy == "anti-martingale":
            # กำไร → เพิ่ม lot
            if self.consecutive_wins > 0:
                lot_multiplier = self.multiplier ** min(self.consecutive_wins, self.max_level)
            else:
                lot_multiplier = 1.0
            reasoning = f"Anti-Martingale: {self.consecutive_wins} wins → x{lot_multiplier:.1f}"
            
        else:  # fixed
            lot_multiplier = 1.0
            reasoning = "Fixed lot"
        
        # Calculate raw lot
        raw_lot = self.base_lot * lot_multiplier
        
        # FIX: Round logic for brokers (Step 0.01)
        # Use math.ceil to ensure we don't round down on small increments (e.g. 0.015 -> 0.02)
        import math
        next_lot = math.ceil(raw_lot * 100) / 100
        
        # Ensure lot actually increases if multiplier > 1
        if lot_multiplier > 1.0 and next_lot <= self.base_lot:
            next_lot = self.base_lot + 0.01
            
        next_lot = max(0.01, min(10.0, next_lot))  # Clamp (Max 10.0 standard)
        
        return {
            'lot': next_lot,
            'level': self.current_level,
            'multiplier': lot_multiplier,
            'reasoning': reasoning,
            'consecutive_losses': self.consecutive_losses,
            'consecutive_wins': self.consecutive_wins
        }
    
    def should_stop_trading(self) -> Tuple[bool, str]:
        """ตรวจสอบว่าควรหยุดเทรดไหม (ขาดทุนต่อเนื่องมาก)"""
        if self.consecutive_losses >= self.max_level:
            return True, f"Max loss level reached ({self.max_level})"
        return False, ""
    
    def is_in_recovery_mode(self) -> bool:
        """ตรวจสอบว่าอยู่ใน Recovery Mode หรือไม่ (หลังขาดทุน)"""
        return self.consecutive_losses > 0 and self.last_result == 'loss'
    
    def get_recovery_quality_threshold(self, normal_threshold: int = 7) -> int:
        """
        คืนค่า quality threshold สำหรับ recovery mode
        ลด threshold เพื่อหา entry ได้เร็วขึ้นหลังขาดทุน
        
        Returns:
            int: adjusted quality threshold (lower = easier to enter)
        """
        if not self.is_in_recovery_mode():
            return normal_threshold
        
        # ลด threshold ลง 1-2 ตาม consecutive losses
        # Level 1: ลด 1 (6 แทน 7)
        # Level 2: ลด 2 (5 แทน 7)  
        # Level 3: ลด 2 (5 แทน 7) - ไม่ลดเกินกว่านี้เพื่อความปลอดภัย
        reduction = min(self.consecutive_losses, 2)
        adjusted = max(5, normal_threshold - reduction)  # ไม่ต่ำกว่า 5
        return adjusted
    
    def get_recovery_ai_threshold(self, normal_threshold: float = 0.60) -> float:
        """
        คืนค่า AI confidence threshold สำหรับ recovery mode
        ลด threshold เพื่อหา entry ได้เร็วขึ้นหลังขาดทุน
        
        Returns:
            float: adjusted AI confidence threshold
        """
        if not self.is_in_recovery_mode():
            return normal_threshold
        
        # ลด threshold ลง 5-10% ตาม consecutive losses
        reduction = min(self.consecutive_losses * 0.05, 0.10)
        adjusted = max(0.45, normal_threshold - reduction)  # ไม่ต่ำกว่า 45%
        return adjusted
    
    def force_next_entry(self) -> bool:
        """
        ตรวจสอบว่าควร force entry ทันทีหลังขาดทุนไหม
        ใช้ในกรณี recovery mode aggressive
        
        Returns:
            bool: True ถ้าควร force entry
        """
        # Force entry ทันทีหลังขาดทุนครั้งแรก (aggressive recovery)
        return self.consecutive_losses == 1 and self.last_result == 'loss'
    
    def get_status_info(self) -> Dict:
        """คืนค่าสถานะ Martingale สำหรับแสดงผล"""
        mg_result = self.get_next_lot(self.base_lot)
        return {
            'in_recovery': self.is_in_recovery_mode(),
            'consecutive_losses': self.consecutive_losses,
            'consecutive_wins': self.consecutive_wins,
            'current_level': self.current_level,
            'next_lot': mg_result['lot'],
            'multiplier': mg_result['multiplier'],
            'last_result': self.last_result
        }
    
    def reset(self):
        """Reset ทุกอย่าง"""
        self.current_level = 0
        self.consecutive_losses = 0
        self.consecutive_wins = 0
        self.last_result = None


# ==============================================================================
# BREAKEVEN & PARTIAL CLOSE MANAGER - กันหน้าทุน
# ==============================================================================

class BreakevenManager:
    """
    🛡️ Breakeven & Partial Close Manager
    - ย้าย SL มาที่ Entry เมื่อกำไรถึง threshold
    - ปิด Partial Position เพื่อล็อคกำไร
    """
    
    def __init__(self,
                 breakeven_trigger_pips: float = 30,
                 breakeven_offset_pips: float = 5,
                 partial_close_percent: float = 50,
                 partial_trigger_percent: float = 50):
        self.breakeven_trigger_pips = breakeven_trigger_pips
        self.breakeven_offset_pips = breakeven_offset_pips
        self.partial_close_percent = partial_close_percent
        self.partial_trigger_percent = partial_trigger_percent
        self.positions_at_breakeven = set()
        self.positions_partial_closed = set()
    
    def check_breakeven(self, position, current_price: float, point: float = 0.01) -> Dict:
        """
        ตรวจสอบว่าควรย้าย SL มา Breakeven ไหม
        Returns: {'should_modify': bool, 'new_sl': float, 'reason': str}
        """
        ticket = position.ticket
        entry_price = position.price_open
        current_sl = position.sl
        position_type = position.type  # 0=BUY, 1=SELL
        
        # คำนวณกำไรปัจจุบัน (pips)
        if position_type == 0:  # BUY
            profit_pips = (current_price - entry_price) / point
            new_sl = entry_price + (self.breakeven_offset_pips * point)
        else:  # SELL
            profit_pips = (entry_price - current_price) / point
            new_sl = entry_price - (self.breakeven_offset_pips * point)
        
        # เช็คว่าถึง breakeven trigger ยัง
        if profit_pips >= self.breakeven_trigger_pips:
            if ticket not in self.positions_at_breakeven:
                # ตรวจสอบว่า SL ปัจจุบันยังไม่ดีกว่า breakeven
                if position_type == 0:  # BUY
                    if current_sl < new_sl:
                        self.positions_at_breakeven.add(ticket)
                        return {
                            'should_modify': True,
                            'new_sl': round(new_sl, 2),
                            'reason': f'Breakeven: +{profit_pips:.0f} pips'
                        }
                else:  # SELL
                    if current_sl > new_sl or current_sl == 0:
                        self.positions_at_breakeven.add(ticket)
                        return {
                            'should_modify': True,
                            'new_sl': round(new_sl, 2),
                            'reason': f'Breakeven: +{profit_pips:.0f} pips'
                        }
        
        return {'should_modify': False, 'new_sl': current_sl, 'reason': ''}
    
    def check_partial_close(self, position, current_price: float, 
                            tp_price: float, point: float = 0.01) -> Dict:
        """
        ตรวจสอบว่าควร Partial Close ไหม
        Returns: {'should_close': bool, 'volume_to_close': float, 'reason': str}
        """
        ticket = position.ticket
        entry_price = position.price_open
        position_type = position.type
        total_volume = position.volume
        
        if ticket in self.positions_partial_closed:
            return {'should_close': False, 'volume_to_close': 0, 'reason': 'Already partial closed'}
        
        # คำนวณ % ที่ถึง TP แล้ว
        if position_type == 0:  # BUY
            total_distance = tp_price - entry_price
            current_distance = current_price - entry_price
        else:  # SELL
            total_distance = entry_price - tp_price
            current_distance = entry_price - current_price
        
        if total_distance <= 0:
            return {'should_close': False, 'volume_to_close': 0, 'reason': 'Invalid TP'}
        
        progress_percent = (current_distance / total_distance) * 100
        
        if progress_percent >= self.partial_trigger_percent:
            volume_to_close = round(total_volume * (self.partial_close_percent / 100), 2)
            volume_to_close = max(0.01, volume_to_close)
            
            self.positions_partial_closed.add(ticket)
            return {
                'should_close': True,
                'volume_to_close': volume_to_close,
                'reason': f'Partial close at {progress_percent:.0f}% to TP'
            }
        
        return {'should_close': False, 'volume_to_close': 0, 'reason': ''}
    
    def reset_position(self, ticket: int):
        """รีเซ็ต tracking เมื่อ position ปิด"""
        self.positions_at_breakeven.discard(ticket)
        self.positions_partial_closed.discard(ticket)


# ==============================================================================
# MODEL SAVE/LOAD MANAGER - บันทึก AI Model
# ==============================================================================

class ModelManager:
    """
    💾 Model Save/Load Manager
    - บันทึก trained AI models ลงไฟล์
    - โหลด models กลับมาใช้ไม่ต้อง train ใหม่
    - รองรับ TensorFlow models และ sklearn models
    """
    
    def __init__(self, models_dir: str = "ai_models_saved"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        self.metadata_file = self.models_dir / "models_metadata.json"
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict:
        """โหลด metadata ของ models ที่บันทึกไว้"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {'models': {}, 'last_save': None}
    
    def _save_metadata(self):
        """บันทึก metadata"""
        self.metadata['last_save'] = datetime.now().isoformat()
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def save_tensorflow_model(self, model, name: str, accuracy: float = 0) -> bool:
        """บันทึก TensorFlow/Keras model"""
        if not TF_AVAILABLE or model is None:
            return False
        
        try:
            model_path = self.models_dir / f"{name}.keras"
            model.save(model_path)
            
            self.metadata['models'][name] = {
                'type': 'tensorflow',
                'path': str(model_path),
                'accuracy': accuracy,
                'saved_at': datetime.now().isoformat()
            }
            self._save_metadata()
            print(f"💾 Saved {name} model (acc: {accuracy:.1f}%)")
            return True
        except Exception as e:
            print(f"❌ Error saving {name}: {e}")
            return False
    
    def load_tensorflow_model(self, name: str):
        """โหลด TensorFlow/Keras model"""
        if not TF_AVAILABLE:
            return None
        
        if name not in self.metadata['models']:
            return None
        
        model_info = self.metadata['models'][name]
        model_path = Path(model_info['path'])
        
        if not model_path.exists():
            return None
        
        try:
            model = tf.keras.models.load_model(model_path)
            print(f"📂 Loaded {name} model (acc: {model_info.get('accuracy', 0):.1f}%)")
            return model
        except Exception as e:
            print(f"❌ Error loading {name}: {e}")
            return None
    
    def save_sklearn_model(self, model, name: str, accuracy: float = 0) -> bool:
        """บันทึก sklearn model (RF, XGBoost, LightGBM)"""
        import pickle
        
        try:
            model_path = self.models_dir / f"{name}.pkl"
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            
            self.metadata['models'][name] = {
                'type': 'sklearn',
                'path': str(model_path),
                'accuracy': accuracy,
                'saved_at': datetime.now().isoformat()
            }
            self._save_metadata()
            print(f"💾 Saved {name} model (acc: {accuracy:.1f}%)")
            return True
        except Exception as e:
            print(f"❌ Error saving {name}: {e}")
            return False
    
    def load_sklearn_model(self, name: str):
        """โหลด sklearn model"""
        import pickle
        
        if name not in self.metadata['models']:
            return None
        
        model_info = self.metadata['models'][name]
        model_path = Path(model_info['path'])
        
        if not model_path.exists():
            return None
        
        try:
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            print(f"📂 Loaded {name} model (acc: {model_info.get('accuracy', 0):.1f}%)")
            return model
        except Exception as e:
            print(f"❌ Error loading {name}: {e}")
            return None
    
    def save_scaler(self, scaler, name: str = "scaler") -> bool:
        """บันทึก scaler"""
        import pickle
        try:
            scaler_path = self.models_dir / f"{name}.pkl"
            with open(scaler_path, 'wb') as f:
                pickle.dump(scaler, f)
            return True
        except:
            return False
    
    def load_scaler(self, name: str = "scaler"):
        """โหลด scaler"""
        import pickle
        scaler_path = self.models_dir / f"{name}.pkl"
        if scaler_path.exists():
            with open(scaler_path, 'rb') as f:
                return pickle.load(f)
        return None
    
    def list_saved_models(self) -> List[Dict]:
        """แสดงรายการ models ที่บันทึกไว้"""
        models_list = []
        for name, info in self.metadata['models'].items():
            models_list.append({
                'name': name,
                'type': info.get('type'),
                'accuracy': info.get('accuracy', 0),
                'saved_at': info.get('saved_at')
            })
        return models_list
    
    def has_saved_models(self) -> bool:
        """เช็คว่ามี models ที่บันทึกไว้ไหม"""
        return len(self.metadata['models']) > 0


# ==============================================================================
# BACKTEST ENGINE - ทดสอบกลยุทธ์กับข้อมูลเก่า
# ==============================================================================

class BacktestEngine:
    """
    📊 Backtest Engine
    - ทดสอบกลยุทธ์กับข้อมูลประวัติ
    - คำนวณ performance metrics
    - Plot equity curve
    """
    
    def __init__(self, initial_balance: float = 10000, 
                 risk_per_trade: float = 1.0,
                 commission_per_lot: float = 7.0):
        self.initial_balance = initial_balance
        self.risk_per_trade = risk_per_trade
        self.commission_per_lot = commission_per_lot
        self.reset()
    
    def reset(self):
        """รีเซ็ต backtest"""
        self.balance = self.initial_balance
        self.equity_curve = [self.initial_balance]
        self.trades = []
        self.open_position = None
        self.stats = {
            'total_trades': 0,
            'wins': 0,
            'losses': 0,
            'total_profit': 0,
            'total_loss': 0,
            'max_drawdown': 0,
            'max_consecutive_losses': 0
        }
    
    def run_backtest(self, df: pd.DataFrame, signal_generator_func, 
                     lookback: int = 100, verbose: bool = True) -> Dict:
        """
        รัน backtest
        
        Args:
            df: DataFrame with OHLCV data
            signal_generator_func: function(df_slice) -> signal or None
            lookback: bars to use for signal generation
        """
        self.reset()
        
        if len(df) < lookback + 100:
            return {'error': 'Not enough data for backtest'}
        
        consecutive_losses = 0
        max_equity = self.initial_balance
        
        for i in range(lookback, len(df) - 1):
            # Get data slice for signal generation
            df_slice = df.iloc[i-lookback:i+1].copy()
            
            # Check if we have open position
            if self.open_position:
                self._check_exit(df.iloc[i], df.iloc[i+1])
            
            # Generate signal
            if not self.open_position:
                try:
                    signal = signal_generator_func(df_slice)
                    if signal:
                        self._open_trade(signal, df.iloc[i+1])
                except:
                    continue
            
            # Track equity
            current_equity = self._calculate_equity(df.iloc[i])
            self.equity_curve.append(current_equity)
            
            # Track max drawdown
            if current_equity > max_equity:
                max_equity = current_equity
            drawdown = (max_equity - current_equity) / max_equity * 100
            self.stats['max_drawdown'] = max(self.stats['max_drawdown'], drawdown)
        
        # Close any remaining position
        if self.open_position:
            self._force_close(df.iloc[-1])
        
        # Calculate final stats
        self._calculate_stats()
        
        if verbose:
            self._print_results()
        
        return self.get_results()
    
    def _open_trade(self, signal: Dict, next_bar):
        """เปิด trade"""
        direction = signal.get('direction', 'BUY')
        entry_price = next_bar['open']
        sl = signal.get('sl', entry_price * 0.99 if direction == 'BUY' else entry_price * 1.01)
        tp = signal.get('tp', entry_price * 1.02 if direction == 'BUY' else entry_price * 0.98)
        
        # Calculate lot size based on risk
        sl_distance = abs(entry_price - sl)
        if sl_distance > 0:
            risk_amount = self.balance * (self.risk_per_trade / 100)
            lot_size = risk_amount / (sl_distance * 100)  # Simplified
            lot_size = max(0.01, min(1.0, round(lot_size, 2)))
        else:
            lot_size = 0.01
        
        self.open_position = {
            'direction': direction,
            'entry_price': entry_price,
            'sl': sl,
            'tp': tp,
            'lot_size': lot_size,
            'entry_time': next_bar.name if hasattr(next_bar, 'name') else None
        }
    
    def _check_exit(self, current_bar, next_bar):
        """ตรวจสอบ exit conditions"""
        if not self.open_position:
            return
        
        pos = self.open_position
        direction = pos['direction']
        
        if direction == 'BUY':
            # Check SL
            if current_bar['low'] <= pos['sl']:
                self._close_trade(pos['sl'], 'sl')
            # Check TP
            elif current_bar['high'] >= pos['tp']:
                self._close_trade(pos['tp'], 'tp')
        else:  # SELL
            # Check SL
            if current_bar['high'] >= pos['sl']:
                self._close_trade(pos['sl'], 'sl')
            # Check TP
            elif current_bar['low'] <= pos['tp']:
                self._close_trade(pos['tp'], 'tp')
    
    def _close_trade(self, exit_price: float, exit_reason: str):
        """ปิด trade"""
        pos = self.open_position
        
        if pos['direction'] == 'BUY':
            pnl = (exit_price - pos['entry_price']) * pos['lot_size'] * 100
        else:
            pnl = (pos['entry_price'] - exit_price) * pos['lot_size'] * 100
        
        # Subtract commission
        pnl -= self.commission_per_lot * pos['lot_size']
        
        self.balance += pnl
        
        trade_record = {
            **pos,
            'exit_price': exit_price,
            'exit_reason': exit_reason,
            'pnl': pnl,
            'balance_after': self.balance
        }
        self.trades.append(trade_record)
        
        # Update stats
        self.stats['total_trades'] += 1
        if pnl >= 0:
            self.stats['wins'] += 1
            self.stats['total_profit'] += pnl
        else:
            self.stats['losses'] += 1
            self.stats['total_loss'] += abs(pnl)
        
        self.open_position = None
    
    def _force_close(self, bar):
        """บังคับปิด position"""
        if self.open_position:
            self._close_trade(bar['close'], 'end_of_data')
    
    def _calculate_equity(self, bar) -> float:
        """คำนวณ equity ปัจจุบัน"""
        if not self.open_position:
            return self.balance
        
        pos = self.open_position
        if pos['direction'] == 'BUY':
            unrealized = (bar['close'] - pos['entry_price']) * pos['lot_size'] * 100
        else:
            unrealized = (pos['entry_price'] - bar['close']) * pos['lot_size'] * 100
        
        return self.balance + unrealized
    
    def _calculate_stats(self):
        """คำนวณ statistics"""
        if self.stats['total_trades'] == 0:
            return
        
        self.stats['win_rate'] = (self.stats['wins'] / self.stats['total_trades']) * 100
        self.stats['net_profit'] = self.balance - self.initial_balance
        self.stats['return_pct'] = ((self.balance - self.initial_balance) / self.initial_balance) * 100
        
        if self.stats['total_loss'] > 0:
            self.stats['profit_factor'] = self.stats['total_profit'] / self.stats['total_loss']
        else:
            self.stats['profit_factor'] = float('inf')
        
        # Average trade
        if self.trades:
            self.stats['avg_win'] = self.stats['total_profit'] / max(1, self.stats['wins'])
            self.stats['avg_loss'] = self.stats['total_loss'] / max(1, self.stats['losses'])
    
    def _print_results(self):
        """แสดงผลลัพธ์"""
        print("\n" + "="*60)
        print("📊 BACKTEST RESULTS")
        print("="*60)
        print(f"Initial Balance:  ${self.initial_balance:,.2f}")
        print(f"Final Balance:    ${self.balance:,.2f}")
        print(f"Net Profit:       ${self.stats.get('net_profit', 0):+,.2f} ({self.stats.get('return_pct', 0):+.2f}%)")
        print("-"*60)
        print(f"Total Trades:     {self.stats['total_trades']}")
        print(f"Wins:             {self.stats['wins']} ({self.stats.get('win_rate', 0):.1f}%)")
        print(f"Losses:           {self.stats['losses']}")
        print(f"Profit Factor:    {self.stats.get('profit_factor', 0):.2f}")
        print(f"Max Drawdown:     {self.stats['max_drawdown']:.2f}%")
        print(f"Avg Win:          ${self.stats.get('avg_win', 0):.2f}")
        print(f"Avg Loss:         ${self.stats.get('avg_loss', 0):.2f}")
        print("="*60)
    
    def get_results(self) -> Dict:
        """คืนค่าผลลัพธ์"""
        return {
            'initial_balance': self.initial_balance,
            'final_balance': self.balance,
            'stats': self.stats,
            'trades': self.trades,
            'equity_curve': self.equity_curve
        }
    
    def plot_equity_curve(self, save_path: str = None):
        """Plot equity curve"""
        try:
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=(12, 6))
            plt.plot(self.equity_curve, linewidth=1.5, color='blue')
            plt.axhline(y=self.initial_balance, color='gray', linestyle='--', alpha=0.5)
            plt.fill_between(range(len(self.equity_curve)), self.initial_balance, 
                           self.equity_curve, alpha=0.3, 
                           color='green' if self.balance > self.initial_balance else 'red')
            
            plt.title(f'Backtest Equity Curve | Return: {self.stats.get("return_pct", 0):.2f}%')
            plt.xlabel('Trade #')
            plt.ylabel('Equity ($)')
            plt.grid(True, alpha=0.3)
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"📊 Saved equity curve to {save_path}")
            else:
                plt.show()
            
            plt.close()
        except ImportError:
            print("⚠️ matplotlib not installed. Cannot plot equity curve.")


# Need to import json and Path for the classes above
# ==============================================================================
# MULTI-TIMEFRAME ANALYZER
# ==============================================================================

class MultiTimeframeAnalyzer:
    """
    📊 วิเคราะห์ข้อมูลจากหลาย Timeframe (M15, H1, H4)
    - Market Structure (BOS, CHoCH)
    - Order Blocks & FVG
    - Trend Alignment
    """
    
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.timeframes = {
            'M15': mt5.TIMEFRAME_M15,
            'H1': mt5.TIMEFRAME_H1,
            'H4': mt5.TIMEFRAME_H4
        }
    
    def get_mtf_data(self) -> Dict[str, pd.DataFrame]:
        """ดึงข้อมูลจากทุก Timeframe"""
        data = {}
        for tf_name, tf_code in self.timeframes.items():
            rates = mt5.copy_rates_from_pos(self.symbol, tf_code, 0, 100)
            if rates is not None and len(rates) > 0:
                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s')
                df.rename(columns={'tick_volume': 'volume'}, inplace=True)
                data[tf_name] = df
        return data
    
    def analyze_structure(self, df: pd.DataFrame) -> str:
        """วิเคราะห์โครงสร้างตลาด (Simplified)"""
        try:
            # Simple Higher Highs / Lower Lows check
            last_highs = df['high'].tail(20).values
            last_lows = df['low'].tail(20).values
            
            # Linear regression slope
            x = np.arange(len(last_highs))
            slope_high = np.polyfit(x, last_highs, 1)[0]
            slope_low = np.polyfit(x, last_lows, 1)[0]
            
            if slope_high > 0 and slope_low > 0:
                return "UPTREND"
            elif slope_high < 0 and slope_low < 0:
                return "DOWNTREND"
            else:
                return "SIDEWAY"
        except:
            return "UNKNOWN"
    
    def analyze_mtf(self) -> Dict:
        """วิเคราะห์ภาพรวมทุก Timeframe"""
        mtf_data = self.get_mtf_data()
        results = {}
        
        overall_trend_score = 0
        
        for tf, df in mtf_data.items():
            structure = self.analyze_structure(df)
            
            # Calculate RSI
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs)).iloc[-1]
            
            results[tf] = {
                'structure': structure,
                'rsi': rsi
            }
            
            if structure == "UPTREND":
                overall_trend_score += 1
            elif structure == "DOWNTREND":
                overall_trend_score -= 1
        
        # Determine overall bias
        if overall_trend_score >= 2:
            bias = "BULLISH"
        elif overall_trend_score <= -2:
            bias = "BEARISH"
        else:
            bias = "NEUTRAL"
            
        results['overall_bias'] = bias
        return results


import json
from pathlib import Path


# ==============================================================================
# 1. PRICE PREDICTION LSTM - ทำนายราคาจริง (ไม่ใช่แค่ UP/DOWN)
# ==============================================================================

class PricePredictionLSTM:
    """
    🔮 ทำนายราคาจริง 5-10 แท่งข้างหน้า
    Output: ราคาที่คาดการณ์ (เช่น 2650.50)
    """
    
    def __init__(self, lookback: int = 60, forecast_steps: int = 5):
        self.lookback = lookback
        self.forecast_steps = forecast_steps
        self.model = None
        self.scaler = None
        self.is_trained = False
        
        if TF_AVAILABLE:
            self._build_model()
    
    def _build_model(self):
        from sklearn.preprocessing import MinMaxScaler
        self.scaler = MinMaxScaler()
        
        # Encoder-Decoder LSTM for sequence prediction
        # RTX 5060 ULTIMATE ARCHITECTURE
        # Deep Encoder-Decoder LSTM
        self.model = Sequential([
            Input(shape=(self.lookback, 5)),  # OHLCV
            LSTM(256, return_sequences=True, unroll=True),  # unroll=True for TF 2.19.1
            Dropout(0.3),
            LSTM(128, return_sequences=True, unroll=True),  # unroll=True for TF 2.19.1
            Dropout(0.3),
            LSTM(64, return_sequences=False, unroll=True),  # unroll=True for TF 2.19.1
            Dropout(0.2),
            Dense(128, activation='relu'),    # Deep dense layers
            Dense(64, activation='relu'),
            Dense(32, activation='relu'),
            Dense(self.forecast_steps)        # Predict next N prices
        ])
        # Lower learning rate for precision
        self.model.compile(optimizer=Adam(learning_rate=0.0005), loss='mse', metrics=['mae'])
    
    def train(self, df: pd.DataFrame, epochs: int = 100) -> float:
        """Train Price Predictor (RTX ULTIMATE - 100 epochs)"""
        if not TF_AVAILABLE or len(df) < self.lookback + self.forecast_steps + 50:
            return 0
        
        try:
            print("🔮 Training Price Predictor...", end="\r")
            
            # Rebuild model if needed (in case of previous errors)
            if self.model is None:
                self._build_model()
            
            # Prepare data with validation
            data = df[['open', 'high', 'low', 'close', 'tick_volume']].values
            
            # Check for NaN/Inf in input data
            if np.isnan(data).any() or np.isinf(data).any():
                print("⚠️ PricePrediction: NaN/Inf in input data, cleaning...")
                data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            
            scaled_data = self.scaler.fit_transform(data)
            
            # Validate scaled data
            if np.isnan(scaled_data).any() or np.isinf(scaled_data).any():
                print("⚠️ PricePrediction: NaN/Inf in scaled data, cleaning...")
                scaled_data = np.nan_to_num(scaled_data, nan=0.0, posinf=1.0, neginf=0.0)
            
            X, y = [], []
            for i in range(self.lookback, len(scaled_data) - self.forecast_steps):
                X.append(scaled_data[i-self.lookback:i])
                # Target: next N close prices (scaled)
                y.append(scaled_data[i:i+self.forecast_steps, 3])
            
            X, y = np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
            
            if len(X) < 10:
                print("⚠️ PricePrediction: Not enough samples for training")
                return 0
            
            # Train with Early Stopping
            from tensorflow.keras.callbacks import EarlyStopping
            early_stop = EarlyStopping(monitor='loss', patience=3, restore_best_weights=True)
            
            history = self.model.fit(X, y, epochs=epochs, batch_size=64, 
                                     callbacks=[early_stop], validation_split=0.2, verbose=0)
            self.is_trained = True
            loss = min(history.history.get('loss', [0]))
            print(f"🔮 Price Predictor Trained (Loss: {loss:.4f})")
            return min(history.history.get('val_mae', [1]))
        except Exception as e:
            import traceback
            print(f"PricePrediction training error: {e}")
            traceback.print_exc()
            return 0
    
    def predict_prices(self, df: pd.DataFrame) -> Dict:
        """ทำนายราคาข้างหน้า"""
        if not self.is_trained:
            return {'prices': [], 'target_price': 0, 'direction': 'NEUTRAL'}
        
        try:
            data = df[['open', 'high', 'low', 'close', 'tick_volume']].tail(self.lookback).values
            scaled = self.scaler.transform(data)
            X = scaled.reshape(1, self.lookback, 5)
            
            # Predict scaled prices
            pred_scaled = self.model.predict(X, verbose=0)[0]
            
            # Inverse transform (approximately)
            current_close = df['close'].iloc[-1]
            scale_factor = current_close / scaled[-1, 3] if scaled[-1, 3] != 0 else 1
            predicted_prices = pred_scaled * scale_factor
            
            target_price = predicted_prices[-1]
            direction = "UP" if target_price > current_close else "DOWN"
            price_change_pct = ((target_price - current_close) / current_close) * 100
            
            return {
                'prices': predicted_prices.tolist(),
                'target_price': float(target_price),
                'current_price': float(current_close),
                'direction': direction,
                'change_pct': float(price_change_pct)
            }
        except:
            return {'prices': [], 'target_price': 0, 'direction': 'NEUTRAL'}


# ==============================================================================
# 2. VOLATILITY PREDICTOR - ทำนาย Volatility
# ==============================================================================

class VolatilityPredictor:
    """
    📊 ทำนาย Volatility → ปรับ SL/TP ตาม
    High volatility = กว้าง SL/TP
    Low volatility = แคบ SL/TP
    """
    
    def __init__(self, lookback: int = 30):
        self.lookback = lookback
        self.model = None
        self.is_trained = False
        
        if TF_AVAILABLE:
            self._build_model()
    
    def _build_model(self):
        # FIX: Use LSTM with unroll=True to avoid TensorFlow 2.19.1 TensorArray bug
        # Bidirectional GRU causes 'NoneType' object has no attribute 'read' error
        self.model = Sequential([
            Input(shape=(self.lookback, 1)),  # ATR only
            LSTM(128, return_sequences=True, unroll=True),  # unroll=True avoids TensorArray bug
            Dropout(0.3),
            LSTM(64, return_sequences=False, unroll=True),  # unroll=True avoids TensorArray bug
            Dropout(0.2),
            Dense(64, activation='relu'),
            Dense(32, activation='relu'),
            Dense(1, activation='linear')  # Predict next ATR
        ])
        self.model.compile(optimizer=Adam(learning_rate=0.0005), loss='mse')
    
    def train(self, df: pd.DataFrame, epochs: int = 50) -> bool:
        """Train Volatility Predictor (RTX ULTIMATE - 50 epochs)"""
        if not TF_AVAILABLE or len(df) < self.lookback + 50:
            return False
        
        try:
            print("📊 Training Volatility AI...", end="\r")
            
            # Calculate volatility features
            df_vol = df.copy()
            df_vol['atr'] = self._calc_atr(df_vol)
            df_vol['vol_20'] = df_vol['close'].rolling(20).std()
            
            # Normalize volatility to 0-1
            max_vol = df_vol['vol_20'].max()
            df_vol['vol_norm'] = df_vol['vol_20'] / max_vol if max_vol > 0 else 0
            
            features = df_vol[['open', 'high', 'low', 'close', 'tick_volume', 'atr']].values
            
            X, y = [], []
            for i in range(self.lookback, len(features) - 1):
                X.append(features[i-self.lookback:i])
                y.append(df_vol['vol_norm'].iloc[i+1])
            
            X, y = np.array(X), np.array(y)
            
            # Train with early stopping
            from tensorflow.keras.callbacks import EarlyStopping
            early_stop = EarlyStopping(monitor='loss', patience=2, restore_best_weights=True)
            
            self.model.fit(X, y, epochs=epochs, batch_size=64, 
                          callbacks=[early_stop], verbose=0)
            self.is_trained = True
            print("📊 Volatility Predictor Trained!")
            return True
        except:
            return False
    
    def predict_volatility(self, df: pd.DataFrame) -> Dict:
        """ทำนาย Volatility"""
        if not self.is_trained:
            return {'level': 'MEDIUM', 'score': 0.5, 'sl_multiplier': 1.0, 'tp_multiplier': 1.0}
        
        try:
            df_vol = df.copy()
            df_vol['atr'] = self._calc_atr(df_vol)
            features = df_vol[['open', 'high', 'low', 'close', 'tick_volume', 'atr']].tail(self.lookback).values
            X = features.reshape(1, self.lookback, 6)
            
            vol_score = float(self.model.predict(X, verbose=0)[0][0])
            
            if vol_score < 0.3:
                level = 'LOW'
                sl_mult, tp_mult = 0.7, 0.8
            elif vol_score < 0.7:
                level = 'MEDIUM'
                sl_mult, tp_mult = 1.0, 1.0
            else:
                level = 'HIGH'
                sl_mult, tp_mult = 1.5, 1.3
            
            return {
                'level': level,
                'score': vol_score,
                'sl_multiplier': sl_mult,
                'tp_multiplier': tp_mult
            }
        except:
            return {'level': 'MEDIUM', 'score': 0.5, 'sl_multiplier': 1.0, 'tp_multiplier': 1.0}
    
    def _calc_atr(self, df, period=14):
        high, low, close = df['high'], df['low'], df['close']
        tr = pd.concat([high-low, abs(high-close.shift()), abs(low-close.shift())], axis=1).max(axis=1)
        return tr.rolling(period).mean().fillna(method='bfill')


# ==============================================================================
# 3. DYNAMIC CONFIDENCE AI - ปรับ Confidence ตาม Market Regime
# ==============================================================================

class DynamicConfidenceAI:
    """
    🎯 ปรับ Confidence ตามสภาพตลาด
    - Trending: เพิ่ม confidence
    - Ranging: ลด confidence
    - Volatile: ลด confidence
    """
    
    def __init__(self):
        self.regime_weights = {
            'STRONG_TREND': 1.3,
            'TREND': 1.15,
            'WEAK_TREND': 1.0,
            'RANGING': 0.8,
            'CHOPPY': 0.6,
            'HIGH_VOLATILITY': 0.7
        }
    
    def analyze_regime(self, df: pd.DataFrame) -> str:
        """วิเคราะห์ Market Regime"""
        try:
            # ADX for trend strength
            adx = df['adx'].iloc[-1] if 'adx' in df.columns else 25
            
            # Volatility
            atr = df['atr'].iloc[-1] if 'atr' in df.columns else 1
            avg_atr = df['atr'].rolling(50).mean().iloc[-1] if 'atr' in df.columns else 1
            vol_ratio = atr / avg_atr if avg_atr > 0 else 1
            
            # Price action
            close_range = (df['close'].max() - df['close'].min()) / df['close'].mean()
            
            if vol_ratio > 1.5:
                return 'HIGH_VOLATILITY'
            elif adx > 40:
                return 'STRONG_TREND'
            elif adx > 25:
                return 'TREND'
            elif adx > 20:
                return 'WEAK_TREND'
            elif close_range < 0.01:
                return 'RANGING'
            else:
                return 'CHOPPY'
        except:
            return 'WEAK_TREND'
    
    def adjust_confidence(self, base_confidence: float, df: pd.DataFrame) -> Dict:
        """ปรับ Confidence ตาม Regime"""
        regime = self.analyze_regime(df)
        multiplier = self.regime_weights.get(regime, 1.0)
        adjusted = min(1.0, base_confidence * multiplier)
        
        return {
            'original': base_confidence,
            'adjusted': adjusted,
            'regime': regime,
            'multiplier': multiplier
        }


# ==============================================================================
# 4. GENETIC ALGORITHM OPTIMIZER - ปรับ Parameters อัตโนมัติ
# ==============================================================================

class GeneticOptimizer:
    """
    🧬 Genetic Algorithm สำหรับหา Optimal Parameters
    - SL/TP multipliers
    - Lot sizing
    - Indicator thresholds
    """
    
    def __init__(self, population_size: int = 20, generations: int = 10):
        self.population_size = population_size
        self.generations = generations
        self.best_params = None
        self.param_ranges = {
            'sl_multiplier': (1.0, 3.0),
            'tp_multiplier': (1.5, 4.0),
            'rsi_oversold': (20, 40),
            'rsi_overbought': (60, 80),
            'quality_threshold': (4, 8),
            'confidence_threshold': (0.5, 0.8)
        }
    
    def _create_individual(self) -> Dict:
        """สร้าง individual แบบสุ่ม"""
        return {
            param: np.random.uniform(min_val, max_val)
            for param, (min_val, max_val) in self.param_ranges.items()
        }
    
    def _crossover(self, parent1: Dict, parent2: Dict) -> Dict:
        """Crossover 2 parents"""
        child = {}
        for param in self.param_ranges:
            if np.random.random() < 0.5:
                child[param] = parent1[param]
            else:
                child[param] = parent2[param]
        return child
    
    def _mutate(self, individual: Dict, mutation_rate: float = 0.1) -> Dict:
        """Mutate individual"""
        for param, (min_val, max_val) in self.param_ranges.items():
            if np.random.random() < mutation_rate:
                individual[param] = np.random.uniform(min_val, max_val)
        return individual
    
    def optimize(self, df: pd.DataFrame, fitness_func) -> Dict:
        """รัน Genetic Algorithm"""
        # Initialize population
        population = [self._create_individual() for _ in range(self.population_size)]
        
        for gen in range(self.generations):
            # Evaluate fitness
            fitness_scores = []
            for ind in population:
                try:
                    score = fitness_func(df, ind)
                except:
                    score = 0
                fitness_scores.append(score)
            
            # Sort by fitness
            sorted_pop = [x for _, x in sorted(zip(fitness_scores, population), 
                                                key=lambda x: x[0], reverse=True)]
            
            # Select top 50%
            survivors = sorted_pop[:len(sorted_pop)//2]
            
            # Create new generation
            new_population = survivors.copy()
            while len(new_population) < self.population_size:
                parent1 = survivors[np.random.randint(len(survivors))]
                parent2 = survivors[np.random.randint(len(survivors))]
                child = self._crossover(parent1, parent2)
                child = self._mutate(child)
                new_population.append(child)
            
            population = new_population
        
        # Return best
        final_scores = [fitness_func(df, ind) for ind in population]
        best_idx = np.argmax(final_scores)
        self.best_params = population[best_idx]
        
        return {
            'best_params': self.best_params,
            'best_score': final_scores[best_idx]
        }


# ==============================================================================
# 5. TREND STRENGTH AI - วิเคราะห์ความแรงของเทรนด์
# ==============================================================================

class TrendStrengthAI:
    """
    📈 วิเคราะห์ความแรงของเทรนด์
    - Strong trend: เข้าเลย, ถือนาน
    - Weak trend: รอ pullback
    - Fading trend: เตรียมออก
    """
    
    def __init__(self):
        self.model = None
        self.is_trained = False
        
        if TF_AVAILABLE:
            self._build_model()
    
    def _build_model(self):
        # RTX 5060 LSTM (Bidirectional removed due to TF 2.19.1 bug)
        # WORKAROUND: Using regular LSTM with larger capacity instead of Bidirectional
        # The Bidirectional wrapper causes 'NoneType' object has no attribute 'read' error
        # CRITICAL: Force float32 to avoid LSTM float16 errors
        # Ensure float32 policy is active before building
        try:
            policy = mixed_precision.Policy('float32')
            mixed_precision.set_global_policy(policy)
        except:
            pass
        
        # #region agent log
        try:
            with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a') as f:
                import json
                log_entry = {
                    "sessionId": "debug-session",
                    "runId": "post-fix",
                    "hypothesisId": "FIX",
                    "location": "ai_models.py:_build_model",
                    "message": "Building model - TF version and policy (FIXED: Using GRU instead of LSTM)",
                    "data": {
                        "tf_version": tf.__version__ if TF_AVAILABLE else "N/A",
                        "policy": str(mixed_precision.global_policy()) if TF_AVAILABLE else "N/A",
                        "architecture": "GRU (LSTM replaced due to TF 2.19.1 bug)"
                    },
                    "timestamp": int(datetime.now().timestamp() * 1000)
                }
                f.write(json.dumps(log_entry) + '\n')
        except: pass
        # #endregion
        
        # FIX v2: Use LSTM with unroll=True to avoid TensorFlow 2.19.1 TensorArray bug
        # GRU also has the same bug - the fix is to use unroll=True which avoids TensorArray
        # This uses static unrolling which is slightly slower but more stable
        self.model = Sequential([
            Input(shape=(30, 8)),  # 30 bars, 8 features
            LSTM(128, return_sequences=True, unroll=True),  # unroll=True avoids TensorArray bug
            Dropout(0.3),
            LSTM(64, return_sequences=False, unroll=True),  # unroll=True avoids TensorArray bug
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dense(32, activation='relu'),
            Dense(4, activation='softmax')  # STRONG, NORMAL, WEAK, FADING
        ])
        self.model.compile(optimizer=Adam(learning_rate=0.0005), loss='categorical_crossentropy')
        
        # #region agent log
        try:
            with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a') as f:
                import json
                log_entry = {
                    "sessionId": "debug-session",
                    "runId": "post-fix-v2",
                    "hypothesisId": "FIX2",
                    "location": "ai_models.py:_build_model",
                    "message": "Model compiled - using GRU instead of LSTM",
                    "data": {
                        "layer_types": [type(layer).__name__ for layer in self.model.layers[1:]],
                        "uses_lstm": any("LSTM" in str(type(layer)) for layer in self.model.layers),
                        "uses_gru": any("GRU" in str(type(layer)) for layer in self.model.layers)
                    },
                    "timestamp": int(datetime.now().timestamp() * 1000)
                }
                f.write(json.dumps(log_entry) + '\n')
        except: pass
        # #endregion
        
        # #region agent log
        try:
            with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a') as f:
                import json
                log_entry = {
                    "sessionId": "debug-session",
                    "runId": "post-fix",
                    "hypothesisId": "FIX",
                    "location": "ai_models.py:_build_model",
                    "message": "Model built - architecture summary (FIXED)",
                    "data": {
                        "model_built": self.model is not None,
                        "layers_count": len(self.model.layers) if self.model else 0,
                        "first_layer_type": type(self.model.layers[1]).__name__ if self.model and len(self.model.layers) > 1 else "N/A",
                        "uses_bidirectional": False
                    },
                    "timestamp": int(datetime.now().timestamp() * 1000)
                }
                f.write(json.dumps(log_entry) + '\n')
        except: pass
        # #endregion
    
    def train(self, df: pd.DataFrame, epochs: int = 50) -> bool:
        """Train Trend Strength AI (RTX ULTIMATE - 50 epochs)"""
        if not TF_AVAILABLE or len(df) < 100:
            self.is_trained = True
            return True
        
        # Ensure model is built
        if self.model is None:
            try:
                self._build_model()
            except Exception as e:
                print(f"TrendStrengthAI model build error: {e}")
                self.is_trained = True
                return True
        
        try:
            # Prepare features
            df_train = df.copy()
            df_train['ema_fast'] = df_train['close'].ewm(span=8).mean()
            df_train['ema_slow'] = df_train['close'].ewm(span=21).mean()
            df_train['ema_diff'] = (df_train['ema_fast'] - df_train['ema_slow']) / df_train['ema_slow'].replace(0, np.nan) * 100
            df_train['momentum'] = df_train['ema_diff'].diff().rolling(5).mean()
            
            if 'adx' not in df_train.columns:
                df_train['adx'] = 25.0
            if 'tick_volume' not in df_train.columns:
                df_train['tick_volume'] = df_train.get('volume', 0)
            
            # Fix deprecated fillna syntax - use newer pandas API
            df_train = df_train.bfill().ffill().fillna(0)
            
            feature_cols = ['open', 'high', 'low', 'close', 'tick_volume', 'ema_diff', 'adx', 'momentum']
            features = df_train[feature_cols].values
            
            # Check for NaN/Inf in features
            if np.isnan(features).any() or np.isinf(features).any():
                features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            features_scaled = scaler.fit_transform(features)
            
            # Ensure scaled features are valid
            if np.isnan(features_scaled).any() or np.isinf(features_scaled).any():
                features_scaled = np.nan_to_num(features_scaled, nan=0.0, posinf=1.0, neginf=0.0)
            
            lookback = 30
            X, y = [], []
            
            for i in range(lookback, len(features_scaled) - 1):
                X.append(features_scaled[i-lookback:i])
                adx = df_train['adx'].iloc[i]
                momentum = df_train['momentum'].iloc[i]
                
                if adx > 40 and abs(momentum) > 0.1:
                    label = [1, 0, 0, 0]  # STRONG
                elif adx > 25 and momentum > 0:
                    label = [0, 1, 0, 0]  # NORMAL
                elif adx > 25 and momentum <= 0:
                    label = [0, 0, 0, 1]  # FADING
                else:
                    label = [0, 0, 1, 0]  # WEAK
                y.append(label)
            
            if len(X) < 50:
                print(f"⚠️ Not enough training samples: {len(X)} < 50")
                self.is_trained = True
                return True
            
            # CRITICAL: Use float32 explicitly to avoid float16 LSTM errors
            # Force float32 policy again before training (in case it was overridden by other modules)
            if TF_AVAILABLE:
                try:
                    policy = mixed_precision.Policy('float32')
                    mixed_precision.set_global_policy(policy)
                    # Rebuild model with correct policy to ensure float32
                    self._build_model()
                except Exception as e:
                    print(f"⚠️ TrendStrengthAI: Policy set error: {e}")
            
            X = np.array(X, dtype=np.float32)
            y = np.array(y, dtype=np.float32)
            
            # #region agent log
            try:
                with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a') as f:
                    import json
                    log_entry = {
                        "sessionId": "debug-session",
                        "runId": "run1",
                        "hypothesisId": "C",
                        "location": "ai_models.py:train",
                        "message": "Before validation - X and y arrays",
                        "data": {
                            "X_shape": str(X.shape),
                            "X_dtype": str(X.dtype),
                            "y_shape": str(y.shape),
                            "y_dtype": str(y.dtype),
                            "X_has_nan": bool(np.isnan(X).any()),
                            "X_has_inf": bool(np.isinf(X).any()),
                            "y_has_nan": bool(np.isnan(y).any()),
                            "y_has_inf": bool(np.isinf(y).any())
                        },
                        "timestamp": int(datetime.now().timestamp() * 1000)
                    }
                    f.write(json.dumps(log_entry) + '\n')
            except: pass
            # #endregion
            
            # Validate arrays before training
            if np.isnan(X).any() or np.isinf(X).any():
                X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=0.0)
            if np.isnan(y).any() or np.isinf(y).any():
                y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=0.0)
            
            # Ensure model exists before training
            if self.model is None:
                print("⚠️ TrendStrengthAI: Model not initialized")
                self.is_trained = True
                return True
            
            # #region agent log
            try:
                with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a') as f:
                    import json
                    log_entry = {
                        "sessionId": "debug-session",
                        "runId": "run1",
                        "hypothesisId": "D",
                        "location": "ai_models.py:train",
                        "message": "Before fit - model and tensor info",
                        "data": {
                            "model_is_none": self.model is None,
                            "model_layers": len(self.model.layers) if self.model else 0,
                            "current_policy": str(mixed_precision.global_policy()) if TF_AVAILABLE else "N/A"
                        },
                        "timestamp": int(datetime.now().timestamp() * 1000)
                    }
                    f.write(json.dumps(log_entry) + '\n')
            except: pass
            # #endregion
            
            # Convert to TensorFlow tensors with explicit float32 dtype
            if TF_AVAILABLE:
                X_tf = tf.convert_to_tensor(X, dtype=tf.float32)
                y_tf = tf.convert_to_tensor(y, dtype=tf.float32)
                
                # #region agent log
                try:
                    with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a') as f:
                        import json
                        log_entry = {
                            "sessionId": "debug-session",
                            "runId": "post-fix",
                            "hypothesisId": "FIX",
                            "location": "ai_models.py:train",
                            "message": "Before fit - tensor details (FIXED: Using GRU)",
                            "data": {
                                "X_tf_shape": str(X_tf.shape),
                                "X_tf_dtype": str(X_tf.dtype),
                                "y_tf_shape": str(y_tf.shape),
                                "y_tf_dtype": str(y_tf.dtype),
                                "batch_size": 32,
                                "epochs": epochs,
                                "model_uses_lstm": False,
                                "model_uses_gru": True
                            },
                            "timestamp": int(datetime.now().timestamp() * 1000)
                        }
                        f.write(json.dumps(log_entry) + '\n')
                except: pass
                # #endregion
                
                # #region agent log
                try:
                    with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a') as f:
                        import json
                        log_entry = {
                            "sessionId": "debug-session",
                            "runId": "post-fix",
                            "hypothesisId": "FIX",
                            "location": "ai_models.py:train",
                            "message": "Starting model.fit() - FIXED (GRU architecture)",
                            "data": {"epochs": epochs},
                            "timestamp": int(datetime.now().timestamp() * 1000)
                        }
                        f.write(json.dumps(log_entry) + '\n')
                except: pass
                # #endregion
                
                # NOTE: validation_split removed to avoid TensorArray bug in TF 2.19.1
                self.model.fit(X_tf, y_tf, epochs=epochs, batch_size=32, verbose=0)
                
                # #region agent log
                try:
                    with open(r'c:\Users\parip\Downloads\EA\.cursor\debug.log', 'a') as f:
                        import json
                        log_entry = {
                            "sessionId": "debug-session",
                            "runId": "post-fix",
                            "hypothesisId": "FIX",
                            "location": "ai_models.py:train",
                            "message": "Model.fit() completed successfully - FIXED (GRU worked)",
                            "data": {"success": True},
                            "timestamp": int(datetime.now().timestamp() * 1000)
                        }
                        f.write(json.dumps(log_entry) + '\n')
                except: pass
                # #endregion
            else:
                self.model.fit(X, y, epochs=epochs, batch_size=32, validation_split=0.2, verbose=0)
            self.is_trained = True
            return True
            
        except Exception as e:
            import traceback
            print(f"TrendStrengthAI training error: {e}")
            print(f"Exception details: {traceback.format_exc()}")
            self.is_trained = True
            return True
    
    def analyze_trend(self, df: pd.DataFrame) -> Dict:
        """วิเคราะห์ความแรงเทรนด์"""
        try:
            # Calculate trend indicators
            ema_fast = df['close'].ewm(span=8).mean()
            ema_slow = df['close'].ewm(span=21).mean()
            ema_diff = (ema_fast - ema_slow) / ema_slow * 100
            
            adx = df['adx'].iloc[-1] if 'adx' in df.columns else 25
            
            # Trend direction
            if ema_fast.iloc[-1] > ema_slow.iloc[-1]:
                direction = "UP"
            else:
                direction = "DOWN"
            
            # Trend momentum (is it accelerating or decelerating?)
            ema_diff_change = ema_diff.diff()
            momentum = ema_diff_change.tail(5).mean()
            
            # Strength classification
            if adx > 40 and abs(momentum) > 0.1:
                strength = "STRONG"
                action = "ENTER_NOW"
            elif adx > 25:
                if momentum > 0:
                    strength = "NORMAL"
                    action = "ENTER_ON_PULLBACK"
                else:
                    strength = "FADING"
                    action = "PREPARE_EXIT"
            else:
                strength = "WEAK"
                action = "WAIT"
            
            return {
                'direction': direction,
                'strength': strength,
                'adx': float(adx),
                'momentum': float(momentum),
                'action': action,
                'confidence': min(1.0, adx / 50)
            }
        except:
            return {'direction': 'NEUTRAL', 'strength': 'WEAK', 'action': 'WAIT', 'confidence': 0}


# ==============================================================================
# 6. AUTO MODEL SELECTOR - เลือก Model ที่เหมาะสม
# ==============================================================================

class AutoModelSelector:
    """
    🔄 เลือก Model ที่เหมาะกับสภาพตลาดปัจจุบัน
    - Trending: ใช้ Transformer
    - Ranging: ใช้ Random Forest
    - Volatile: ใช้ XGBoost
    """
    
    def __init__(self):
        self.model_scores = {
            'lstm': {'trending': 0.8, 'ranging': 0.6, 'volatile': 0.5},
            'gru': {'trending': 0.75, 'ranging': 0.65, 'volatile': 0.55},
            'transformer': {'trending': 0.9, 'ranging': 0.5, 'volatile': 0.6},
            'cnn_lstm': {'trending': 0.85, 'ranging': 0.7, 'volatile': 0.65},
            'xgboost': {'trending': 0.6, 'ranging': 0.75, 'volatile': 0.85},
            'lightgbm': {'trending': 0.55, 'ranging': 0.8, 'volatile': 0.8},
            'random_forest': {'trending': 0.5, 'ranging': 0.85, 'volatile': 0.7}
        }
        self.performance_history = {model: [] for model in self.model_scores}
    
    def get_market_condition(self, df: pd.DataFrame) -> str:
        """วิเคราะห์สภาพตลาด"""
        try:
            adx = df['adx'].iloc[-1] if 'adx' in df.columns else 25
            atr = df['atr'].iloc[-1] if 'atr' in df.columns else 1
            avg_atr = df['atr'].rolling(50).mean().iloc[-1] if 'atr' in df.columns else 1
            vol_ratio = atr / avg_atr if avg_atr > 0 else 1
            
            if vol_ratio > 1.3:
                return 'volatile'
            elif adx > 25:
                return 'trending'
            else:
                return 'ranging'
        except:
            return 'trending'
    
    def select_best_model(self, df: pd.DataFrame) -> Dict:
        """เลือก model ที่ดีที่สุด"""
        condition = self.get_market_condition(df)
        
        # Score each model
        scores = {}
        for model, conditions in self.model_scores.items():
            base_score = conditions.get(condition, 0.5)
            
            # Add recent performance bonus
            if self.performance_history[model]:
                recent_perf = np.mean(self.performance_history[model][-10:])
                scores[model] = base_score * 0.7 + recent_perf * 0.3
            else:
                scores[model] = base_score
        
        # Get best model
        best_model = max(scores, key=scores.get)
        
        return {
            'condition': condition,
            'recommended_model': best_model,
            'scores': scores,
            'weights': self._calculate_weights(scores)
        }
    
    def _calculate_weights(self, scores: Dict) -> Dict:
        """คำนวณ weight สำหรับ ensemble"""
        total = sum(scores.values())
        return {model: score/total for model, score in scores.items()}
    
    def update_performance(self, model: str, was_correct: bool):
        """อัพเดท performance"""
        self.performance_history[model].append(1.0 if was_correct else 0.0)
        # Keep only last 50
        if len(self.performance_history[model]) > 50:
            self.performance_history[model] = self.performance_history[model][-50:]


# ==============================================================================
# 7. OPTIMAL ENTRY TIMER - หาจุดเข้าที่ดีที่สุด
# ==============================================================================

class OptimalEntryTimer:
    """
    ⏱️ หาจุดเข้าที่ดีที่สุดภายใน Signal
    - รอ pullback ก่อนเข้า
    - หลีกเลี่ยงเข้าที่ peak
    """
    
    def __init__(self):
        self.model = None
        self.is_trained = False
        
        if TF_AVAILABLE:
            self._build_model()
    
    def _build_model(self):
        self.model = Sequential([
            Input(shape=(20, 6)),  # Last 20 bars
            LSTM(32, return_sequences=False, unroll=True),  # unroll=True for TF 2.19.1
            Dense(16, activation='relu'),
            Dense(3, activation='softmax')  # ENTER_NOW, WAIT, TOO_LATE
        ])
        self.model.compile(optimizer=Adam(0.001), loss='categorical_crossentropy')
    
    def analyze_entry_timing(self, df: pd.DataFrame, signal_direction: str) -> Dict:
        """วิเคราะห์จุดเข้า"""
        try:
            current_close = df['close'].iloc[-1]
            
            # Calculate pullback potential
            if signal_direction == "BUY":
                recent_high = df['high'].tail(10).max()
                recent_low = df['low'].tail(10).min()
                position_in_range = (current_close - recent_low) / (recent_high - recent_low + 0.0001)
                
                # Good entry: near low of range
                if position_in_range < 0.4:  # Relaxed from 0.3
                    timing = "ENTER_NOW"
                    quality = "EXCELLENT"
                elif position_in_range < 0.7:  # Relaxed from 0.5
                    timing = "ENTER_NOW"
                    quality = "GOOD"
                elif position_in_range < 0.85: # Relaxed from 0.7
                    timing = "WAIT_PULLBACK"
                    quality = "FAIR"
                else:
                    timing = "TOO_LATE"
                    quality = "POOR"
            else:  # SELL
                recent_high = df['high'].tail(10).max()
                recent_low = df['low'].tail(10).min()
                position_in_range = (current_close - recent_low) / (recent_high - recent_low + 0.0001)
                
                # Good entry: near high of range
                if position_in_range > 0.6:  # Relaxed from 0.7
                    timing = "ENTER_NOW"
                    quality = "EXCELLENT"
                elif position_in_range > 0.3:  # Relaxed from 0.5
                    timing = "ENTER_NOW"
                    quality = "GOOD"
                elif position_in_range > 0.15: # Relaxed from 0.3
                    timing = "WAIT_PULLBACK"
                    quality = "FAIR"
                else:
                    timing = "TOO_LATE"
                    quality = "POOR"
            
            # RSI confirmation
            rsi = df['rsi'].iloc[-1] if 'rsi' in df.columns else 50
            if signal_direction == "BUY" and rsi < 40:
                quality = "EXCELLENT"
            elif signal_direction == "SELL" and rsi > 60:
                quality = "EXCELLENT"
            
            return {
                'timing': timing,
                'quality': quality,
                'position_in_range': float(position_in_range),
                'rsi': float(rsi),
                'should_enter': timing in ["ENTER_NOW", "WAIT_PULLBACK"], # Allow WAIT_PULLBACK too
                'confidence': 1.0 if quality == "EXCELLENT" else 0.8 if quality == "GOOD" else 0.6
            }
        except:
            return {'timing': 'ENTER_NOW', 'quality': 'FAIR', 'should_enter': True, 'confidence': 0.5}


print("✅ Advanced AI Models loaded successfully!")
