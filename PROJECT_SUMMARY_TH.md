# 📊 สรุปโปรเจกต์ Gold SMC AI Trading Bot

## 🎯 โปรเจกต์นี้คืออะไร?

**Gold SMC AI Trading Bot** - บอทเทรดทองคำอัตโนมัติที่ใช้:
- **AI (7 Models)** - LSTM, GRU, RF, Transformer, CNN-LSTM, XGBoost, LightGBM
- **SMC (Smart Money Concepts)** - Order Blocks, FVG, OTE, BOS/CHoCH
- **Risk Management** - Dynamic lot sizing, trailing stop, breakeven
- **Multi-Timeframe** - วิเคราะห์ M5, M15, H1, H4

---

## 📁 โครงสร้างไฟล์

### ไฟล์หลัก

1. **`gold_smc_ai_bot.py`** (5,600+ บรรทัด)
   - ไฟล์หลัก - Main bot loop
   - Configuration, Signal Generation, Main Execution

2. **`ultra_ai_predictor.py`**
   - AI Models: XGBoost, LightGBM, TCN
   - Feature Engineering (100+ indicators)
   - Market Regime Detection

3. **`smc_indicators.py`**
   - SMC Indicators: Order Blocks, FVG, OTE, BOS/CHoCH
   - Support/Resistance, Supply/Demand Zones

4. **`trade_executor.py`**
   - เปิด/ปิดเทรด
   - Trailing Stop, Breakeven Management
   - Structure Change Detection

5. **`risk_manager.py`**
   - Risk Checks: Spread, Daily Loss, Drawdown, Balance
   - Dynamic Lot Sizing

6. **`mt5_connection.py`**
   - MT5 Connection Management
   - Auto-recovery, Health Checks

### ไฟล์ใหม่ (ปรับปรุงล่าสุด)

7. **`entry_evaluator.py`** ⭐ NEW
   - Entry Signal Evaluation
   - Priority System (6 entry types)

8. **`position_manager.py`** ⭐ NEW
   - Dynamic SL/TP Calculation
   - Improved Trailing Stop

9. **`ai_smc_integration.py`** ⭐ NEW
   - AI-SMC Confluence Scoring
   - AI Validation & Zone Filtering

---

## 🔧 ฟังก์ชันหลัก

### 1. Signal Generation (`generate_signals()`)
```
Input: Market Data (OHLCV) + AI Prediction
Process:
  1. วิเคราะห์ SMC Indicators (OB, FVG, OTE, BOS/CHoCH)
  2. คำนวณ Quality Score (0-14 points)
  3. ประเมิน Entry Conditions
  4. คำนวณ SL/TP
Output: Trading Signal (BUY/SELL) หรือ None
```

### 2. AI Prediction (`UltraAIPredictor`)
```
Input: Market Data (120 candles)
Process:
  1. Feature Engineering (100+ indicators)
  2. AI Models Prediction (XGBoost, LightGBM, TCN)
  3. Ensemble Voting
  4. Confidence Calibration
Output: Direction (UP/DOWN/NEUTRAL) + Confidence (0-1)
```

### 3. Risk Management (`risk_manager.py`)
```
Functions:
- check_spread() - ตรวจ spread
- check_daily_loss_limit() - ตรวจ daily loss
- check_max_drawdown() - ตรวจ drawdown
- calculate_dynamic_lot_size() - คำนวณ lot size
- can_trade() - ตรวจสอบว่าสามารถเทรดได้หรือไม่
```

### 4. Trade Execution (`trade_executor.py`)
```
Functions:
- open_trade() - เปิดเทรด (Scalper + Runner)
- manage_trailing_stop() - จัดการ trailing stop
- modify_sl() - แก้ไข SL
- check_structure_change() - ตรวจ structure change
```

### 5. SMC Indicators (`smc_indicators.py`)
```
Functions:
- find_order_blocks() - หา Order Blocks
- find_fvg() - หา Fair Value Gaps
- get_ote_zone() - คำนวณ OTE Zone
- detect_liquidity_sweep() - ตรวจจับ Liquidity Sweep
- find_swing_points() - หา Swing High/Low
- get_market_structure() - วิเคราะห์ Market Structure
- detect_bos() - ตรวจจับ Break of Structure
- detect_choch() - ตรวจจับ Change of Character
- find_support_resistance() - หา S/R Levels
```

---

## 🔄 Flow การทำงาน

### Main Loop
```
1. Connect MT5
2. Initialize AI Models
3. Start Threads:
   - market_data_task() - อัพเดท market data ทุก 2 วินาที
   - ai_task() - วิเคราะห์ AI ทุกวินาที
4. Main Loop:
   - Get Market Data
   - AI Prediction
   - Generate Signals
   - Open Trades (ถ้ามี signal)
   - Manage Positions (trailing stop, breakeven)
   - Process Closed Trades
   - Update Dashboard
```

### Signal Generation Flow
```
1. Get Market Data (OHLCV)
2. Calculate Indicators (RSI, EMA, ATR, ADX, etc.)
3. AI Prediction (UltraAIPredictor)
4. SMC Analysis (OB, FVG, OTE, BOS/CHoCH)
5. Entry Evaluation (EntrySignalEvaluator)
6. AI-SMC Integration (AISMConfluence)
7. Quality Score Calculation
8. Dynamic SL/TP Calculation
9. Return Signal (ถ้า quality >= threshold)
```

### Trade Execution Flow
```
1. Receive Signal
2. Risk Checks (spread, loss limit, drawdown, balance)
3. Calculate Lot Size (dynamic)
4. Open Trade (Scalper + Runner)
5. Store Trade Info
6. Send Discord Alert
7. Monitor Position (trailing stop, breakeven)
```

---

## 📊 Classes หลัก

### 1. `UltraAIPredictor`
- **หน้าที่:** AI Prediction
- **Models:** XGBoost, LightGBM, TCN
- **Features:** 100+ indicators, Market Regime Detection

### 2. `EntrySignalEvaluator`
- **หน้าที่:** ประเมิน Entry Signals
- **Entry Types:** 6 types (AI_HIGH_CONFIDENCE, STRUCTURE_BREAK, etc.)
- **Priority System:** เลือก entry ที่ดีที่สุด

### 3. `AISMConfluence`
- **หน้าที่:** ผสาน AI กับ SMC
- **Features:** Confluence Scoring, AI Validation, Zone Filtering

### 4. `TradeLogger`
- **หน้าที่:** บันทึกและติดตามผลเทรด
- **Features:** Daily Stats, Win Rate, P/L Tracking

### 5. `Config`
- **หน้าที่:** Configuration
- **Settings:** Symbols, Timeframe, Risk %, Thresholds

---

## 🎮 การใช้งาน

### เริ่มต้น
```bash
python gold_smc_ai_bot.py
```

### Backtest
```bash
python gold_smc_ai_bot.py --backtest 30 10000
# Backtest 30 วัน, Balance $10,000
```

### Options
- `--backtest` หรือ `-b` - รัน backtest mode
- `--mtf` หรือ `-mtf` - ใช้ multi-timeframe backtest
- `--help` หรือ `-h` - แสดง help

---

## ⚙️ Configuration

### หลัก (`gold_smc_ai_bot.py` - Config class)

```python
# Symbols
symbols: ["XAUUSD.iux"]  # เทรดทองคำ

# Timeframe
timeframe: M5  # 5 นาที

# Risk Management
risk_per_trade_percent: 1.0  # Risk 1% per trade
max_trades: 2  # จำกัด 2 positions
max_lot_size: 0.05  # Lot สูงสุด 0.05

# Quality Score
min_quality_score: 7  # Minimum 7/14 points

# AI Settings
ai_confidence_threshold: 0.65  # 65% confidence

# Trailing Stop
use_trailing_stop: True
trailing_stop_pips: 300
trailing_start_pips: 100
trailing_step_pips: 50
```

---

## 📈 Output Files

- `trade_history.json` - ประวัติเทรด
- `trading_stats.json` - สถิติการเทรด
- `dashboard_data.json` - ข้อมูลสำหรับ web dashboard
- `test_output.txt` - KPI metrics

---

## 🌐 Web Dashboard

**Location:** `web_dashboard/`

**Features:**
- Real-time market data
- AI predictions
- Open positions
- Trading statistics
- Account info

**Start:**
```bash
cd web_dashboard
# Backend
python backend/main.py
# Frontend
npm run dev
```

---

## 🔍 Key Functions Summary

### Market Data
- `get_candles()` - ดึงข้อมูล OHLCV จาก MT5
- `calculate_indicators()` - คำนวณ indicators (RSI, EMA, ATR, etc.)
- `get_current_price()` - ราคาปัจจุบัน

### Signal Generation
- `generate_signals()` - สร้าง trading signals
- `calculate_quality_score()` - คำนวณ quality score (0-14)
- `calculate_adaptive_ai_threshold()` - ปรับ AI threshold

### Trade Management
- `open_trade()` - เปิดเทรด
- `manage_trailing_stop()` - จัดการ trailing stop
- `modify_sl()` - แก้ไข SL
- `check_structure_change()` - ตรวจ structure change

### Risk Management
- `can_trade()` - ตรวจสอบว่าสามารถเทรดได้
- `calculate_dynamic_lot_size()` - คำนวณ lot size
- `check_spread()` - ตรวจ spread
- `check_daily_loss_limit()` - ตรวจ daily loss
- `check_max_drawdown()` - ตรวจ drawdown

### SMC Analysis
- `find_order_blocks()` - หา Order Blocks
- `find_fvg()` - หา Fair Value Gaps
- `get_ote_zone()` - คำนวณ OTE Zone
- `detect_bos()` - ตรวจจับ BOS
- `detect_choch()` - ตรวจจับ CHoCH
- `find_support_resistance()` - หา S/R Levels

### AI
- `UltraAIPredictor.predict()` - AI prediction
- `UltraAIPredictor.train()` - Train AI models
- `AISMConfluence.calculate_confluence_score()` - AI-SMC confluence

---

## 🎯 Entry Types

1. **AI_HIGH_CONFIDENCE** - AI confidence >= 90%
2. **STRUCTURE_BREAK** - BOS/CHoCH signals
3. **TREND_FOLLOWING** - ตาม trend + zones
4. **MOMENTUM** - Momentum แรง + volume
5. **REVERSAL** - Reversal ที่ S/R
6. **STANDARD** - Entry ปกติ

---

## 📊 Quality Score System (0-14 points)

- **AI Confirmation:** 0-4 points (weighted)
- **Market Structure:** 0-2.5 points (weighted)
- **SMC Zones:** 0-3.5 points (OB, FVG, OTE)
- **Liquidity Sweep:** 1 point
- **Supply/Demand & S/R:** 0-2 points
- **BOS/CHoCH:** 1.5 points
- **TradingView:** 0.5 points
- **Confluence Bonus:** 1-2 points

---

## 🛡️ Risk Management Features

- ✅ Spread Filter (max 50 points)
- ✅ Daily Loss Limit (5%)
- ✅ Max Drawdown (15%)
- ✅ Min Balance ($10)
- ✅ Max Trades (2 positions)
- ✅ Dynamic Lot Sizing (1% risk per trade)
- ✅ Trailing Stop (ATR-based)
- ✅ Breakeven Management

---

## 🚀 Features

- ✅ 7-Model AI Ensemble
- ✅ SMC Indicators (OB, FVG, OTE, BOS/CHoCH)
- ✅ Multi-Timeframe Analysis
- ✅ Dynamic SL/TP
- ✅ ATR-based Trailing Stop
- ✅ Structure-based Breakeven
- ✅ AI-SMC Integration
- ✅ Priority-based Entry System
- ✅ Weighted Quality Scoring
- ✅ Adaptive AI Threshold
- ✅ Discord Notifications
- ✅ Web Dashboard
- ✅ Backtest Mode

---

## 📝 สรุป

**Gold SMC AI Trading Bot** เป็นบอทเทรดทองคำอัตโนมัติที่:
- ใช้ AI (7 models) + SMC Indicators
- มี Risk Management ครบถ้วน
- Entry Logic แบบ priority system
- Dynamic SL/TP และ Trailing Stop
- Web Dashboard สำหรับ monitoring

**พร้อมใช้งาน:** `python gold_smc_ai_bot.py`

