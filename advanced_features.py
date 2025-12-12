"""
📊 ADVANCED FEATURE ENGINEERING v2.0
=====================================
State-of-the-art features สำหรับ Trading AI:

🔬 FEATURES:
1. Wavelet Transform - Denoise price data
2. Entropy Features - Sample Entropy, Permutation Entropy
3. Fractal Dimension - Hurst Exponent
4. Order Flow Features - Buy/Sell Pressure
5. Cross-Asset Correlation - DXY, US10Y
6. Market Microstructure - Spread, Volume Profile

Author: AI Trading Bot
Version: 2.0
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy import stats
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ===== Optional Imports =====
SCIPY_AVAILABLE = True
PYWT_AVAILABLE = False

try:
    from scipy.signal import butter, filtfilt
    from scipy.stats import entropy, kurtosis, skew
except:
    SCIPY_AVAILABLE = False

try:
    import pywt
    PYWT_AVAILABLE = True
    print("🌊 Wavelet Transform Available!")
except ImportError:
    print("⚠️ PyWavelets not available. Install: pip install PyWavelets")


# ==============================================================================
# 1. WAVELET TRANSFORM - DENOISE PRICE DATA
# ==============================================================================

class WaveletDenoiser:
    """
    🌊 Wavelet Transform for Price Denoising
    - Removes noise while preserving important patterns
    - Multi-resolution analysis
    - Better signal extraction
    """
    
    def __init__(self, wavelet='db4', level=3, threshold_mode='soft'):
        self.wavelet = wavelet
        self.level = level
        self.threshold_mode = threshold_mode
    
    def denoise(self, data: np.ndarray) -> np.ndarray:
        """Denoise signal using Wavelet Transform"""
        if not PYWT_AVAILABLE:
            return data
        
        try:
            # Wavelet decomposition
            coeffs = pywt.wavedec(data, self.wavelet, level=self.level)
            
            # Calculate threshold (Universal threshold)
            sigma = np.median(np.abs(coeffs[-1])) / 0.6745
            threshold = sigma * np.sqrt(2 * np.log(len(data)))
            
            # Apply soft/hard thresholding to detail coefficients
            new_coeffs = [coeffs[0]]  # Keep approximation
            for i in range(1, len(coeffs)):
                if self.threshold_mode == 'soft':
                    new_coeffs.append(pywt.threshold(coeffs[i], threshold, mode='soft'))
                else:
                    new_coeffs.append(pywt.threshold(coeffs[i], threshold, mode='hard'))
            
            # Reconstruct
            return pywt.waverec(new_coeffs, self.wavelet)[:len(data)]
            
        except Exception as e:
            return data
    
    def extract_features(self, data: np.ndarray) -> Dict:
        """Extract features from wavelet decomposition"""
        if not PYWT_AVAILABLE:
            return {}
        
        try:
            coeffs = pywt.wavedec(data, self.wavelet, level=self.level)
            
            features = {}
            
            # Energy at each level
            total_energy = 0
            for i, coeff in enumerate(coeffs):
                energy = np.sum(coeff ** 2)
                features[f'wavelet_energy_L{i}'] = energy
                total_energy += energy
            
            # Relative energy distribution
            for i in range(len(coeffs)):
                features[f'wavelet_rel_energy_L{i}'] = features[f'wavelet_energy_L{i}'] / (total_energy + 1e-10)
            
            # Entropy at each level
            for i, coeff in enumerate(coeffs):
                features[f'wavelet_entropy_L{i}'] = self._wavelet_entropy(coeff)
            
            return features
            
        except:
            return {}
    
    def _wavelet_entropy(self, coeff: np.ndarray) -> float:
        """Calculate entropy of wavelet coefficients"""
        coeff_squared = coeff ** 2
        total = np.sum(coeff_squared)
        if total == 0:
            return 0
        prob = coeff_squared / total
        return -np.sum(prob * np.log2(prob + 1e-10))


# ==============================================================================
# 2. ENTROPY FEATURES
# ==============================================================================

class EntropyCalculator:
    """
    🎲 Entropy Features for Market Complexity Analysis
    - Sample Entropy - Regularity of time series
    - Permutation Entropy - Complexity measure
    - Approximate Entropy - Predictability
    """
    
    def __init__(self, m=2, r=0.2):
        self.m = m  # Embedding dimension
        self.r = r  # Tolerance (as ratio of std)
    
    def sample_entropy(self, data: np.ndarray) -> float:
        """
        Sample Entropy - Measures regularity/predictability
        Low = more regular, High = more random
        """
        try:
            N = len(data)
            r_val = self.r * np.std(data)
            
            def _count_matches(template_length):
                count = 0
                for i in range(N - template_length):
                    for j in range(i + 1, N - template_length):
                        if np.max(np.abs(data[i:i+template_length] - data[j:j+template_length])) <= r_val:
                            count += 1
                return count
            
            A = _count_matches(self.m + 1)
            B = _count_matches(self.m)
            
            if A == 0 or B == 0:
                return 0
            
            return -np.log(A / B)
            
        except:
            return 0
    
    def permutation_entropy(self, data: np.ndarray, order=3, delay=1) -> float:
        """
        Permutation Entropy - Complexity measure
        Based on ordinal patterns
        """
        try:
            from itertools import permutations
            import math
            
            N = len(data)
            permutation_list = list(permutations(range(order)))
            
            # Create ordinal patterns
            patterns = []
            for i in range(N - delay * (order - 1)):
                pattern = [data[i + j * delay] for j in range(order)]
                patterns.append(tuple(np.argsort(pattern)))
            
            # Count occurrences
            counter = Counter(patterns)
            total = len(patterns)
            
            # Calculate entropy
            probs = [count / total for count in counter.values()]
            return -sum(p * np.log2(p) for p in probs) / np.log2(math.factorial(order))
            
        except:
            return 0.5
    
    def approximate_entropy(self, data: np.ndarray) -> float:
        """
        Approximate Entropy - Similar to Sample Entropy
        Measures system regularity
        """
        try:
            N = len(data)
            r_val = self.r * np.std(data)
            
            def _phi(m):
                x = np.array([data[i:i+m] for i in range(N - m + 1)])
                C = np.zeros(N - m + 1)
                
                for i in range(N - m + 1):
                    dist = np.max(np.abs(x - x[i]), axis=1)
                    C[i] = np.sum(dist <= r_val) / (N - m + 1)
                
                return np.mean(np.log(C + 1e-10))
            
            return abs(_phi(self.m) - _phi(self.m + 1))
            
        except:
            return 0
    
    def extract_all(self, data: np.ndarray) -> Dict:
        """Extract all entropy features"""
        return {
            'sample_entropy': self.sample_entropy(data),
            'permutation_entropy': self.permutation_entropy(data),
            'approximate_entropy': self.approximate_entropy(data)
        }


# ==============================================================================
# 3. FRACTAL DIMENSION - HURST EXPONENT
# ==============================================================================

class FractalAnalyzer:
    """
    📐 Fractal Analysis for Market Behavior
    - Hurst Exponent - Trend persistence
    - Fractal Dimension - Market complexity
    - DFA - Detrended Fluctuation Analysis
    
    Hurst Interpretation:
    - H < 0.5: Mean-reverting (anti-persistent)
    - H = 0.5: Random walk
    - H > 0.5: Trending (persistent)
    """
    
    def hurst_exponent(self, data: np.ndarray) -> float:
        """
        Calculate Hurst Exponent using R/S Analysis
        """
        try:
            N = len(data)
            if N < 20:
                return 0.5
            
            # Calculate returns
            returns = np.diff(np.log(data + 1e-10))
            
            max_k = min(N // 2, 100)
            RS = []
            n_list = []
            
            for n in range(10, max_k):
                n_list.append(n)
                
                # Divide into subseries
                num_subseries = N // n
                rs_values = []
                
                for i in range(num_subseries):
                    subseries = returns[i*n:(i+1)*n]
                    
                    # Mean-adjusted cumulative sum
                    mean_adj = subseries - np.mean(subseries)
                    cumsum = np.cumsum(mean_adj)
                    
                    # Range
                    R = np.max(cumsum) - np.min(cumsum)
                    
                    # Standard deviation
                    S = np.std(subseries, ddof=1) + 1e-10
                    
                    rs_values.append(R / S)
                
                RS.append(np.mean(rs_values))
            
            # Linear regression on log-log plot
            log_n = np.log(n_list)
            log_RS = np.log(RS)
            
            slope, _, _, _, _ = stats.linregress(log_n, log_RS)
            
            return float(np.clip(slope, 0, 1))
            
        except:
            return 0.5
    
    def fractal_dimension(self, data: np.ndarray) -> float:
        """
        Calculate Fractal Dimension using Box-Counting
        FD = 2 - H (approximately)
        """
        H = self.hurst_exponent(data)
        return 2 - H
    
    def dfa(self, data: np.ndarray, order=1) -> float:
        """
        Detrended Fluctuation Analysis
        More robust measure of long-range correlations
        """
        try:
            N = len(data)
            if N < 20:
                return 0.5
            
            # Cumulative sum
            y = np.cumsum(data - np.mean(data))
            
            # Define scales
            scales = np.unique(np.logspace(1, np.log10(N // 4), 20).astype(int))
            
            F = []
            valid_scales = []
            
            for n in scales:
                if n < 4:
                    continue
                    
                num_segments = N // n
                if num_segments < 2:
                    continue
                
                rms_list = []
                
                for i in range(num_segments):
                    segment = y[i*n:(i+1)*n]
                    
                    # Polynomial fit (detrending)
                    x = np.arange(n)
                    coeffs = np.polyfit(x, segment, order)
                    trend = np.polyval(coeffs, x)
                    
                    # RMS of residuals
                    rms = np.sqrt(np.mean((segment - trend) ** 2))
                    rms_list.append(rms)
                
                F.append(np.mean(rms_list))
                valid_scales.append(n)
            
            if len(valid_scales) < 2:
                return 0.5
            
            # Linear regression
            log_n = np.log(valid_scales)
            log_F = np.log(F)
            
            slope, _, _, _, _ = stats.linregress(log_n, log_F)
            
            return float(np.clip(slope, 0, 2))
            
        except:
            return 0.5
    
    def extract_all(self, data: np.ndarray) -> Dict:
        """Extract all fractal features"""
        H = self.hurst_exponent(data)
        return {
            'hurst_exponent': H,
            'fractal_dimension': 2 - H,
            'dfa_alpha': self.dfa(data),
            'is_trending': H > 0.55,
            'is_mean_reverting': H < 0.45
        }


# ==============================================================================
# 4. ORDER FLOW FEATURES
# ==============================================================================

class OrderFlowAnalyzer:
    """
    📊 Order Flow Analysis
    - Buy/Sell Pressure
    - Volume Profile
    - VWAP deviation
    - Cumulative Delta approximation
    """
    
    def calculate_buy_sell_pressure(self, df: pd.DataFrame) -> Dict:
        """
        Estimate Buy/Sell pressure from OHLCV data
        """
        try:
            # Method 1: Close position in range
            high = df['high'].values
            low = df['low'].values
            close = df['close'].values
            volume = df['tick_volume'].values if 'tick_volume' in df.columns else df.get('volume', np.ones(len(df))).values
            
            range_val = high - low + 1e-10
            close_position = (close - low) / range_val  # 0 = close at low, 1 = close at high
            
            buy_volume = close_position * volume
            sell_volume = (1 - close_position) * volume
            
            # Recent pressure (last 10 bars)
            recent_buy = np.sum(buy_volume[-10:])
            recent_sell = np.sum(sell_volume[-10:])
            total = recent_buy + recent_sell + 1e-10
            
            # Cumulative delta (approximation)
            delta = buy_volume - sell_volume
            cumulative_delta = np.cumsum(delta)
            
            return {
                'buy_pressure': recent_buy / total,
                'sell_pressure': recent_sell / total,
                'pressure_ratio': recent_buy / (recent_sell + 1e-10),
                'cumulative_delta': float(cumulative_delta[-1]),
                'delta_trend': 'BULLISH' if cumulative_delta[-1] > cumulative_delta[-10] else 'BEARISH',
                'pressure_direction': 'BUY' if recent_buy > recent_sell else 'SELL'
            }
            
        except Exception as e:
            return {
                'buy_pressure': 0.5,
                'sell_pressure': 0.5,
                'pressure_ratio': 1.0,
                'cumulative_delta': 0,
                'delta_trend': 'NEUTRAL',
                'pressure_direction': 'NEUTRAL'
            }
    
    def volume_profile(self, df: pd.DataFrame, n_bins=20) -> Dict:
        """
        Create Volume Profile (simplified)
        Identify high volume nodes (HVN) and low volume nodes (LVN)
        """
        try:
            close = df['close'].values
            volume = df['tick_volume'].values if 'tick_volume' in df.columns else np.ones(len(df))
            
            # Create price bins
            price_min, price_max = close.min(), close.max()
            bins = np.linspace(price_min, price_max, n_bins + 1)
            
            # Accumulate volume in each bin
            volume_at_price = np.zeros(n_bins)
            for i in range(len(close)):
                bin_idx = min(int((close[i] - price_min) / (price_max - price_min + 1e-10) * n_bins), n_bins - 1)
                volume_at_price[bin_idx] += volume[i]
            
            # Point of Control (POC) - highest volume price
            poc_idx = np.argmax(volume_at_price)
            poc_price = (bins[poc_idx] + bins[poc_idx + 1]) / 2
            
            # Value Area (70% of volume)
            sorted_indices = np.argsort(volume_at_price)[::-1]
            total_vol = np.sum(volume_at_price)
            va_volume = 0
            va_indices = []
            
            for idx in sorted_indices:
                va_volume += volume_at_price[idx]
                va_indices.append(idx)
                if va_volume >= 0.7 * total_vol:
                    break
            
            va_high = bins[max(va_indices) + 1]
            va_low = bins[min(va_indices)]
            
            current_price = close[-1]
            
            return {
                'poc': float(poc_price),
                'value_area_high': float(va_high),
                'value_area_low': float(va_low),
                'price_vs_poc': 'ABOVE' if current_price > poc_price else 'BELOW',
                'in_value_area': va_low <= current_price <= va_high,
                'distance_to_poc_pct': abs(current_price - poc_price) / poc_price * 100
            }
            
        except Exception as e:
            return {}
    
    def vwap_analysis(self, df: pd.DataFrame) -> Dict:
        """
        VWAP and VWAP bands analysis
        """
        try:
            typical_price = (df['high'] + df['low'] + df['close']) / 3
            volume = df['tick_volume'] if 'tick_volume' in df.columns else pd.Series(np.ones(len(df)))
            
            cum_vol = volume.cumsum()
            cum_tp_vol = (typical_price * volume).cumsum()
            
            vwap = cum_tp_vol / cum_vol
            
            # VWAP std deviation bands
            squared_diff = ((typical_price - vwap) ** 2 * volume).cumsum()
            std_dev = np.sqrt(squared_diff / cum_vol)
            
            current_price = df['close'].iloc[-1]
            current_vwap = vwap.iloc[-1]
            current_std = std_dev.iloc[-1]
            
            # Z-score relative to VWAP
            z_score = (current_price - current_vwap) / (current_std + 1e-10)
            
            return {
                'vwap': float(current_vwap),
                'vwap_upper_1std': float(current_vwap + current_std),
                'vwap_lower_1std': float(current_vwap - current_std),
                'vwap_upper_2std': float(current_vwap + 2 * current_std),
                'vwap_lower_2std': float(current_vwap - 2 * current_std),
                'price_vs_vwap': 'ABOVE' if current_price > current_vwap else 'BELOW',
                'vwap_z_score': float(z_score),
                'vwap_deviation_pct': (current_price - current_vwap) / current_vwap * 100
            }
            
        except Exception as e:
            return {}


# ==============================================================================
# 5. CROSS-ASSET CORRELATION
# ==============================================================================

class CrossAssetAnalyzer:
    """
    🌐 Cross-Asset Correlation Analysis
    - DXY (Dollar Index) correlation with Gold
    - US10Y yields correlation
    - S&P500 correlation
    """
    
    def __init__(self):
        self.correlations_cache = {}
    
    def calculate_rolling_correlation(self, series1: pd.Series, series2: pd.Series, 
                                       window: int = 20) -> pd.Series:
        """Calculate rolling correlation"""
        return series1.rolling(window).corr(series2)
    
    def analyze_gold_correlations(self, gold_df: pd.DataFrame, 
                                   dxy_df: pd.DataFrame = None,
                                   yields_df: pd.DataFrame = None) -> Dict:
        """
        Analyze Gold correlations with other assets
        """
        result = {
            'gold_dxy_corr': None,
            'gold_yields_corr': None,
            'correlation_regime': 'UNKNOWN'
        }
        
        try:
            gold_returns = gold_df['close'].pct_change().dropna()
            
            # DXY correlation (typically negative)
            if dxy_df is not None and len(dxy_df) > 0:
                dxy_returns = dxy_df['close'].pct_change().dropna()
                
                # Align data
                common_index = gold_returns.index.intersection(dxy_returns.index)
                if len(common_index) >= 20:
                    corr = gold_returns[common_index].corr(dxy_returns[common_index])
                    result['gold_dxy_corr'] = float(corr)
                    
                    # Normal: Gold and DXY are negatively correlated
                    if corr < -0.3:
                        result['dxy_regime'] = 'NORMAL_NEGATIVE'
                    elif corr > 0.3:
                        result['dxy_regime'] = 'ABNORMAL_POSITIVE'
                    else:
                        result['dxy_regime'] = 'DECORRELATED'
            
            # Yields correlation (typically negative)
            if yields_df is not None and len(yields_df) > 0:
                yields_returns = yields_df['close'].pct_change().dropna()
                
                common_index = gold_returns.index.intersection(yields_returns.index)
                if len(common_index) >= 20:
                    corr = gold_returns[common_index].corr(yields_returns[common_index])
                    result['gold_yields_corr'] = float(corr)
                    
                    if corr < -0.3:
                        result['yields_regime'] = 'NORMAL_NEGATIVE'
                    elif corr > 0.3:
                        result['yields_regime'] = 'ABNORMAL_POSITIVE'
                    else:
                        result['yields_regime'] = 'DECORRELATED'
            
            # Overall regime
            dxy_corr = result.get('gold_dxy_corr', 0) or 0
            yields_corr = result.get('gold_yields_corr', 0) or 0
            
            if dxy_corr < -0.3 and yields_corr < -0.3:
                result['correlation_regime'] = 'RISK_OFF'  # Classic safe haven
            elif dxy_corr > 0.3:
                result['correlation_regime'] = 'UNUSUAL'
            else:
                result['correlation_regime'] = 'MIXED'
                
        except Exception as e:
            pass
        
        return result
    
    def get_implied_direction(self, gold_df: pd.DataFrame, dxy_change: float = None) -> str:
        """
        Get implied direction based on cross-asset moves
        If DXY is rising (positive change), Gold typically falls
        """
        if dxy_change is not None:
            if dxy_change > 0.1:  # DXY rising
                return "BEARISH"  # Gold tends to fall
            elif dxy_change < -0.1:  # DXY falling
                return "BULLISH"  # Gold tends to rise
        
        return "NEUTRAL"


# ==============================================================================
# 6. ADVANCED FEATURE ENGINEERING PIPELINE
# ==============================================================================

class AdvancedFeatureEngineer:
    """
    🔧 Complete Feature Engineering Pipeline
    Combines all advanced features into a single class
    """
    
    def __init__(self):
        self.wavelet = WaveletDenoiser()
        self.entropy = EntropyCalculator()
        self.fractal = FractalAnalyzer()
        self.order_flow = OrderFlowAnalyzer()
        self.cross_asset = CrossAssetAnalyzer()
        self.scaler = None
    
    def extract_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract all advanced features
        """
        features = pd.DataFrame(index=df.index)
        close = df['close'].values
        
        # 1. Basic OHLCV
        features['close'] = close
        features['returns'] = df['close'].pct_change()
        features['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # 2. Wavelet Features
        if PYWT_AVAILABLE:
            denoised = self.wavelet.denoise(close)
            features['close_denoised'] = denoised
            features['noise_level'] = close - denoised
            
            wavelet_features = self.wavelet.extract_features(close[-100:])
            for key, value in wavelet_features.items():
                features[key] = value
        
        # 3. Entropy Features (use last 100 bars)
        if len(close) >= 100:
            entropy_features = self.entropy.extract_all(close[-100:])
            for key, value in entropy_features.items():
                features[key] = value
        
        # 4. Fractal Features
        if len(close) >= 100:
            fractal_features = self.fractal.extract_all(close[-100:])
            for key, value in fractal_features.items():
                if isinstance(value, (int, float)):
                    features[key] = value
        
        # 5. Order Flow Features
        order_flow_features = self.order_flow.calculate_buy_sell_pressure(df)
        for key, value in order_flow_features.items():
            if isinstance(value, (int, float)):
                features[f'order_flow_{key}'] = value
        
        # 6. Volume Profile (reduced to key metrics)
        volume_profile = self.order_flow.volume_profile(df)
        for key in ['poc', 'value_area_high', 'value_area_low', 'distance_to_poc_pct']:
            if key in volume_profile:
                features[f'volume_profile_{key}'] = volume_profile[key]
        
        # 7. VWAP Features
        vwap_features = self.order_flow.vwap_analysis(df)
        for key in ['vwap', 'vwap_z_score', 'vwap_deviation_pct']:
            if key in vwap_features:
                features[f'vwap_{key}'] = vwap_features[key]
        
        # 8. Statistical Features
        window = 20
        features['volatility_20'] = df['close'].rolling(window).std()
        features['skewness_20'] = df['close'].rolling(window).apply(lambda x: skew(x), raw=True)
        features['kurtosis_20'] = df['close'].rolling(window).apply(lambda x: kurtosis(x), raw=True)
        
        # 9. Price Position Features
        features['close_vs_high_20'] = (df['close'] - df['high'].rolling(window).max()) / df['close']
        features['close_vs_low_20'] = (df['close'] - df['low'].rolling(window).min()) / df['close']
        
        # 10. Momentum Features
        for period in [5, 10, 20]:
            features[f'momentum_{period}'] = df['close'].pct_change(period)
            features[f'roc_{period}'] = (df['close'] - df['close'].shift(period)) / df['close'].shift(period)
        
        # Fill NaN
        features = features.fillna(method='bfill').fillna(method='ffill').fillna(0)
        
        return features
    
    def get_market_complexity_score(self, df: pd.DataFrame) -> Dict:
        """
        Calculate overall market complexity score
        """
        close = df['close'].values[-100:]
        
        # Entropy (higher = more complex/random)
        entropy_score = self.entropy.sample_entropy(close)
        
        # Hurst (closer to 0.5 = more random)
        hurst = self.fractal.hurst_exponent(close)
        hurst_deviation = abs(hurst - 0.5)
        
        # Combine into complexity score
        complexity = (entropy_score / 2) + (1 - hurst_deviation)  # Normalize
        
        if complexity > 0.7:
            regime = "HIGH_COMPLEXITY"
            trading_advice = "REDUCE_POSITION"
        elif complexity < 0.3:
            regime = "LOW_COMPLEXITY"
            trading_advice = "INCREASE_CONFIDENCE"
        else:
            regime = "NORMAL"
            trading_advice = "STANDARD"
        
        return {
            'complexity_score': float(complexity),
            'entropy': float(entropy_score),
            'hurst': float(hurst),
            'regime': regime,
            'trading_advice': trading_advice
        }


# ==============================================================================
# MAIN EXPORT
# ==============================================================================

print("✅ Advanced Feature Engineering v2.0 loaded successfully!")
print(f"   - Wavelet Transform: {'✓' if PYWT_AVAILABLE else '✗'}")
print(f"   - SciPy: {'✓' if SCIPY_AVAILABLE else '✗'}")
