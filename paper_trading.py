"""
Paper Trading Mode
==================
Simulates trades without using real money
"""

import logging
from typing import Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path

logger = logging.getLogger(__name__)


class TradeStatus(Enum):
    """Paper trade status"""
    OPEN = "open"
    CLOSED = "closed"
    STOPPED_OUT = "stopped_out"
    TAKE_PROFIT = "take_profit"


@dataclass
class PaperTrade:
    """Paper trade data structure"""
    ticket: int
    symbol: str
    direction: str  # BUY or SELL
    entry_price: float
    sl: float
    tp: float
    lot_size: float
    exit_price: Optional[float] = None
    entry_time: datetime = field(default_factory=datetime.now)
    exit_time: Optional[datetime] = None
    status: TradeStatus = TradeStatus.OPEN
    profit: float = 0.0
    entry_type: Optional[str] = None
    quality_score: Optional[int] = None


class PaperTradingEngine:
    """
    Paper trading engine for simulating trades
    
    Features:
    - Simulate trades without real money
    - Track paper trading performance
    - Compare with real trading
    """
    
    def __init__(self, initial_balance: float = 10000.0, state_file: str = "paper_trading.json"):
        """
        Initialize paper trading engine
        
        Args:
            initial_balance: Starting balance
            state_file: File to save state
        """
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.equity = initial_balance
        self.state_file = Path(state_file)
        self.trades: List[PaperTrade] = []
        self.open_trades: Dict[int, PaperTrade] = {}
        self.next_ticket = 1
        self.load_state()
    
    def open_trade(self, signal: Dict, current_price: float) -> Optional[int]:
        """
        Open paper trade
        
        Args:
            signal: Trading signal
            current_price: Current market price
            
        Returns:
            Trade ticket or None if failed
        """
        try:
            # Calculate required margin (simplified)
            symbol = signal.get('symbol', 'XAUUSD')
            lot_size = signal.get('lot_size', 0.01)
            direction = signal.get('direction')
            
            # Simplified margin calculation (1 lot = $1000 margin for gold)
            required_margin = lot_size * 1000
            
            if self.equity < required_margin:
                logger.warning(f"Paper trading: Insufficient equity. Required: ${required_margin:.2f}, Available: ${self.equity:.2f}")
                return None
            
            # Create paper trade
            trade = PaperTrade(
                ticket=self.next_ticket,
                symbol=symbol,
                direction=direction,
                entry_price=current_price,
                sl=signal.get('sl', current_price * 0.99),
                tp=signal.get('tp', current_price * 1.01),
                lot_size=lot_size,
                entry_type=signal.get('entry_type'),
                quality_score=signal.get('quality')
            )
            
            self.open_trades[trade.ticket] = trade
            self.trades.append(trade)
            self.next_ticket += 1
            
            logger.info(f"📄 Paper Trade Opened: {direction} {lot_size} lot @ {current_price:.2f} (Ticket: {trade.ticket})")
            self.save_state()
            
            return trade.ticket
            
        except Exception as e:
            logger.error(f"Error opening paper trade: {e}")
            return None
    
    def update_trades(self, current_prices: Dict[str, float]):
        """
        Update open trades with current prices
        
        Args:
            current_prices: Dictionary of symbol -> current price
        """
        for ticket, trade in list(self.open_trades.items()):
            current_price = current_prices.get(trade.symbol)
            if current_price is None:
                continue
            
            # Check SL/TP
            if trade.direction == "BUY":
                if current_price <= trade.sl:
                    self._close_trade(ticket, current_price, TradeStatus.STOPPED_OUT)
                elif current_price >= trade.tp:
                    self._close_trade(ticket, current_price, TradeStatus.TAKE_PROFIT)
            else:  # SELL
                if current_price >= trade.sl:
                    self._close_trade(ticket, current_price, TradeStatus.STOPPED_OUT)
                elif current_price <= trade.tp:
                    self._close_trade(ticket, current_price, TradeStatus.TAKE_PROFIT)
            
            # Update floating P/L
            self._update_floating_pl()
    
    def _close_trade(self, ticket: int, exit_price: float, status: TradeStatus):
        """Close paper trade"""
        if ticket not in self.open_trades:
            return
        
        trade = self.open_trades[ticket]
        trade.exit_price = exit_price
        trade.exit_time = datetime.now()
        trade.status = status
        
        # Calculate profit
        if trade.direction == "BUY":
            price_diff = exit_price - trade.entry_price
        else:  # SELL
            price_diff = trade.entry_price - exit_price
        
        # Simplified profit calculation (1 lot = $10 per 0.01 price movement for gold)
        price_move_pips = price_diff / 0.01  # Assuming 0.01 = 1 pip
        trade.profit = price_move_pips * trade.lot_size * 10
        
        # Update balance
        self.balance += trade.profit
        self.equity = self.balance
        
        # Remove from open trades
        del self.open_trades[ticket]
        
        logger.info(
            f"📄 Paper Trade Closed: {status.value} "
            f"Profit: ${trade.profit:+.2f} "
            f"(Ticket: {ticket})"
        )
        
        self.save_state()
    
    def _update_floating_pl(self):
        """Update floating profit/loss for open trades"""
        total_floating = 0.0
        
        for trade in self.open_trades.values():
            # This would need current price, simplified here
            # In real implementation, get from market data
            total_floating += trade.profit
        
        self.equity = self.balance + total_floating
    
    def close_trade_manually(self, ticket: int, exit_price: float) -> bool:
        """
        Manually close trade
        
        Args:
            ticket: Trade ticket
            exit_price: Exit price
            
        Returns:
            True if successful
        """
        if ticket not in self.open_trades:
            return False
        
        self._close_trade(ticket, exit_price, TradeStatus.CLOSED)
        return True
    
    def get_statistics(self) -> Dict:
        """Get paper trading statistics"""
        closed_trades = [t for t in self.trades if t.status != TradeStatus.OPEN]
        open_trades = [t for t in self.trades if t.status == TradeStatus.OPEN]
        
        if not closed_trades:
            return {
                'total_trades': 0,
                'open_trades': len(open_trades),
                'win_rate': 0.0,
                'total_profit': 0.0,
                'balance': self.balance,
                'equity': self.equity,
                'return_percent': 0.0
            }
        
        winning_trades = [t for t in closed_trades if t.profit > 0]
        losing_trades = [t for t in closed_trades if t.profit <= 0]
        total_profit = sum(t.profit for t in closed_trades)
        return_percent = ((self.balance - self.initial_balance) / self.initial_balance) * 100
        
        return {
            'total_trades': len(closed_trades),
            'open_trades': len(open_trades),
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': len(winning_trades) / len(closed_trades) if closed_trades else 0.0,
            'total_profit': total_profit,
            'avg_profit': total_profit / len(closed_trades) if closed_trades else 0.0,
            'balance': self.balance,
            'equity': self.equity,
            'initial_balance': self.initial_balance,
            'return_percent': return_percent,
            'drawdown': self._calculate_drawdown()
        }
    
    def _calculate_drawdown(self) -> float:
        """Calculate maximum drawdown"""
        if not self.trades:
            return 0.0
        
        peak = self.initial_balance
        max_dd = 0.0
        current_balance = self.initial_balance
        
        for trade in sorted(self.trades, key=lambda t: t.entry_time):
            if trade.status != TradeStatus.OPEN:
                current_balance += trade.profit
                if current_balance > peak:
                    peak = current_balance
                dd = ((peak - current_balance) / peak) * 100
                if dd > max_dd:
                    max_dd = dd
        
        return max_dd
    
    def save_state(self):
        """Save paper trading state to file"""
        try:
            state = {
                'initial_balance': self.initial_balance,
                'balance': self.balance,
                'equity': self.equity,
                'next_ticket': self.next_ticket,
                'trades': [
                    {
                        'ticket': t.ticket,
                        'symbol': t.symbol,
                        'direction': t.direction,
                        'entry_price': t.entry_price,
                        'exit_price': t.exit_price,
                        'sl': t.sl,
                        'tp': t.tp,
                        'lot_size': t.lot_size,
                        'entry_time': t.entry_time.isoformat(),
                        'exit_time': t.exit_time.isoformat() if t.exit_time else None,
                        'status': t.status.value,
                        'profit': t.profit,
                        'entry_type': t.entry_type,
                        'quality_score': t.quality_score
                    }
                    for t in self.trades
                ]
            }
            
            with open(self.state_file, 'w') as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving paper trading state: {e}")
    
    def load_state(self):
        """Load paper trading state from file"""
        if not self.state_file.exists():
            return
        
        try:
            with open(self.state_file, 'r') as f:
                state = json.load(f)
            
            self.initial_balance = state.get('initial_balance', 10000.0)
            self.balance = state.get('balance', self.initial_balance)
            self.equity = state.get('equity', self.balance)
            self.next_ticket = state.get('next_ticket', 1)
            
            # Load trades
            self.trades = []
            self.open_trades = {}
            
            for trade_data in state.get('trades', []):
                trade = PaperTrade(
                    ticket=trade_data['ticket'],
                    symbol=trade_data['symbol'],
                    direction=trade_data['direction'],
                    entry_price=trade_data['entry_price'],
                    exit_price=trade_data.get('exit_price'),
                    sl=trade_data['sl'],
                    tp=trade_data['tp'],
                    lot_size=trade_data['lot_size'],
                    entry_time=datetime.fromisoformat(trade_data['entry_time']),
                    exit_time=datetime.fromisoformat(trade_data['exit_time']) if trade_data.get('exit_time') else None,
                    status=TradeStatus(trade_data['status']),
                    profit=trade_data.get('profit', 0.0),
                    entry_type=trade_data.get('entry_type'),
                    quality_score=trade_data.get('quality_score')
                )
                
                self.trades.append(trade)
                if trade.status == TradeStatus.OPEN:
                    self.open_trades[trade.ticket] = trade
            
            logger.info(f"Loaded paper trading state: {len(self.trades)} trades, {len(self.open_trades)} open")
        except Exception as e:
            logger.error(f"Error loading paper trading state: {e}")


# Global paper trading engine instance
_paper_trading: Optional[PaperTradingEngine] = None


def get_paper_trading(initial_balance: float = 10000.0) -> PaperTradingEngine:
    """Get global paper trading engine instance"""
    global _paper_trading
    if _paper_trading is None:
        _paper_trading = PaperTradingEngine(initial_balance)
    return _paper_trading

