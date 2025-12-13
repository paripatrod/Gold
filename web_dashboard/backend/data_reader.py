"""
Data Reader for Web Dashboard
อ่านข้อมูลจาก JSON files และ MT5 API
"""
import json
import os
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import MetaTrader5 as mt5

# Base directory (parent of web_dashboard)
BASE_DIR = Path(__file__).parent.parent.parent


def read_json_file(filename: str) -> dict:
    """อ่าน JSON file จาก base directory"""
    filepath = BASE_DIR / filename
    if not filepath.exists():
        return {}
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error reading {filename}: {e}")
        return {}


def get_account_data() -> Dict:
    """ดึงข้อมูลบัญชีจาก MT5"""
    try:
        if not mt5.initialize():
            return {}
        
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
            'leverage': account.leverage,
            'currency': account.currency,
            'server': account.server,
            'company': account.company
        }
    except Exception as e:
        print(f"Error getting account data: {e}")
        return {}


def get_market_data(symbol: str = "XAUUSD") -> Dict:
    """ดึงข้อมูลตลาดจาก MT5"""
    try:
        if not mt5.initialize():
            return {}
        
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return {}
        
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            return {}
        
        return {
            'symbol': symbol,
            'bid': tick.bid,
            'ask': tick.ask,
            'spread': tick.ask - tick.bid,
            'time': tick.time,
            'volume': tick.volume,
            'point': symbol_info.point,
            'digits': symbol_info.digits
        }
    except Exception as e:
        print(f"Error getting market data: {e}")
        return {}


def get_positions_data(symbol: str = "XAUUSD") -> List[Dict]:
    """ดึงข้อมูล positions ที่เปิดอยู่"""
    try:
        if not mt5.initialize():
            return []
        
        positions = mt5.positions_get(symbol=symbol)
        if positions is None:
            return []
        
        result = []
        for pos in positions:
            result.append({
                'ticket': pos.ticket,
                'symbol': pos.symbol,
                'type': 'BUY' if pos.type == 0 else 'SELL',
                'volume': pos.volume,
                'price_open': pos.price_open,
                'price_current': pos.price_current,
                'profit': pos.profit,
                'swap': pos.swap,
                'time_open': pos.time,
                'sl': pos.sl,
                'tp': pos.tp
            })
        
        return result
    except Exception as e:
        print(f"Error getting positions data: {e}")
        return []


def get_trading_stats() -> Dict:
    """อ่าน trading statistics จาก JSON"""
    stats = read_json_file('trading_stats.json')
    
    # Calculate additional stats
    daily_stats = stats.get('daily_stats', {})
    today = datetime.now().strftime('%Y-%m-%d')
    today_stats = daily_stats.get(today, {})
    
    # Calculate win rate
    wins = today_stats.get('wins', 0)
    losses = today_stats.get('losses', 0)
    total = wins + losses
    win_rate = (wins / total * 100) if total > 0 else 0
    
    return {
        'daily_stats': daily_stats,
        'today_stats': today_stats,
        'win_rate': win_rate,
        'wins': wins,
        'losses': losses,
        'daily_pnl': today_stats.get('profit', 0),
        'starting_balance': stats.get('starting_balance', 0)
    }


def get_trade_history(limit: int = 50) -> List[Dict]:
    """อ่าน trade history"""
    history = read_json_file('trade_history.json')
    if isinstance(history, list):
        return history[-limit:]
    return []


def calculate_drawdown(balance: float, equity: float) -> float:
    """คำนวณ drawdown percentage"""
    if balance <= 0:
        return 0.0
    return ((balance - equity) / balance) * 100


def get_dashboard_data() -> Dict:
    """รวมข้อมูลทั้งหมดสำหรับ dashboard"""
    try:
        # Try to get from exported data first
        export_data = read_dashboard_export()
        if export_data and export_data.get('timestamp'):
            return export_data
        
        # Fallback to reading from MT5 and JSON files
        account = get_account_data()
        market = get_market_data()
        positions = get_positions_data()
        stats = get_trading_stats()
        
        # Calculate drawdown
        drawdown = 0.0
        if account:
            drawdown = calculate_drawdown(account.get('balance', 0), account.get('equity', 0))
        
        return {
            'account': account or {},
            'market': market or {},
            'positions': positions or [],
            'stats': stats or {},
            'drawdown': drawdown,
            'timestamp': datetime.now().isoformat(),
            'ai': {'direction': 'NEUTRAL', 'confidence': 0.0, 'trained': False},
            'signal': None
        }
    except Exception as e:
        print(f"Error in get_dashboard_data: {e}")
        import traceback
        traceback.print_exc()
        # Return minimal structure
        return {
            'timestamp': datetime.now().isoformat(),
            'account': {},
            'market': {},
            'positions': [],
            'stats': {},
            'drawdown': 0.0,
            'ai': {'direction': 'NEUTRAL', 'confidence': 0.0, 'trained': False},
            'signal': None,
            'error': str(e)
        }


def read_dashboard_export() -> Dict:
    """อ่านข้อมูลจาก dashboard_data.json (exported by bot)"""
    return read_json_file('dashboard_data.json')

