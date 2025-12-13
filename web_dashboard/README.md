# Trading Bot Web Dashboard

เว็บแดชบอร์ดสำหรับ Trading Bot ที่สวยงามและแสดงข้อมูลแบบ real-time

## Features

- 📊 แสดงข้อมูลครบถ้วน: Account, Market, AI Predictions, Trades, Positions, Signals
- 🔄 Real-time updates ผ่าน WebSocket
- 🎨 UI สวยงามด้วย Tailwind CSS และ dark theme
- 📱 Responsive design (รองรับทั้ง desktop และ mobile)
- ⚡ Fast และ lightweight

## Prerequisites

- Python 3.8+
- Node.js 16+
- npm หรือ yarn
- Trading Bot ต้องรันอยู่ (gold_smc_ai_bot.py)

## Installation

### 1. Install Backend Dependencies

```bash
cd web_dashboard
pip install -r requirements.txt
```

### 2. Install Frontend Dependencies

```bash
cd frontend
npm install
```

## Usage

### วิธีที่ 1: ใช้ Start Scripts (แนะนำ)

**Windows (Command Prompt):**
```bash
cd web_dashboard
start.bat
```

**Windows (PowerShell):**
```powershell
cd web_dashboard
.\start.ps1
```

หรือถ้าอยู่ใน directory อื่น:
```powershell
cd C:\Users\parip\Downloads\EA\web_dashboard
.\start.ps1
```

**Linux/Mac:**
```bash
cd web_dashboard
chmod +x start.sh
./start.sh
```

### วิธีที่ 2: รันแยกกัน

**Terminal 1 - Backend:**
```bash
cd web_dashboard/backend
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2 - Frontend:**
```bash
cd web_dashboard/frontend
npm run dev
```

## Access

- **Frontend Dashboard:** http://localhost:3000
- **Backend API:** http://localhost:8000
- **API Docs:** http://localhost:8000/docs

## Architecture

```
Trading Bot (gold_smc_ai_bot.py)
    ↓ (writes dashboard_data.json)
FastAPI Backend (Port 8000)
    ↓ (WebSocket/HTTP)
React Frontend (Port 3000)
    ↓
Browser
```

## API Endpoints

- `GET /api/account` - Account information
- `GET /api/market` - Market data
- `GET /api/ai` - AI predictions
- `GET /api/trades` - Trading statistics
- `GET /api/positions` - Open positions
- `GET /api/signals` - Current signals
- `GET /api/stats` - Performance statistics
- `GET /api/dashboard` - All data in one call
- `WS /ws` - WebSocket for real-time updates

## Notes

- Dashboard อ่านข้อมูลจาก `dashboard_data.json` ที่ bot export ออกมา
- Bot ต้องรันอยู่ก่อนเพื่อให้ dashboard แสดงข้อมูลได้
- Dashboard จะอัพเดทอัตโนมัติทุก 2 วินาทีผ่าน WebSocket
- ถ้า WebSocket ไม่ได้ จะ fallback เป็น HTTP polling ทุก 5 วินาที

## Troubleshooting

**Dashboard ไม่แสดงข้อมูล:**
- ตรวจสอบว่า bot รันอยู่และ export ข้อมูลลง `dashboard_data.json`
- ตรวจสอบว่า FastAPI backend รันอยู่ที่ port 8000
- เปิด browser console เพื่อดู error messages

**WebSocket ไม่เชื่อมต่อ:**
- ตรวจสอบว่า backend รันอยู่
- Dashboard จะใช้ HTTP polling แทนอัตโนมัติ

**Port ถูกใช้งานแล้ว:**
- แก้ไข port ใน `vite.config.js` (frontend) และ `main.py` (backend)

