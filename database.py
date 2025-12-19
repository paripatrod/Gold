"""
Database Integration Module
===========================
SQLite database for storing trade history, statistics, and metrics
"""

import logging
import sqlite3
import json
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager
import pandas as pd

logger = logging.getLogger(__name__)


class TradingDatabase:
    """
    SQLite database for trading data
    
    Tables:
    - trades: Trade history
    - statistics: Daily/weekly statistics
    - ai_predictions: AI prediction history
    - metrics: Performance metrics
    - signals: Signal history
    """
    
    def __init__(self, db_path: str = "trading_bot.db"):
        """
        Initialize database
        
        Args:
            db_path: Path to database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
    
    @contextmanager
    def _get_connection(self):
        """Get database connection with context manager"""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"Database error: {e}")
            raise
        finally:
            conn.close()
    
    def _init_database(self):
        """Initialize database schema"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Trades table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket INTEGER UNIQUE NOT NULL,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL,
                    sl REAL,
                    tp REAL,
                    lot_size REAL NOT NULL,
                    profit REAL,
                    entry_time TIMESTAMP NOT NULL,
                    exit_time TIMESTAMP,
                    exit_reason TEXT,
                    entry_type TEXT,
                    quality_score INTEGER,
                    ai_direction TEXT,
                    ai_confidence REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Statistics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS statistics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date DATE UNIQUE NOT NULL,
                    total_trades INTEGER DEFAULT 0,
                    winning_trades INTEGER DEFAULT 0,
                    losing_trades INTEGER DEFAULT 0,
                    total_profit REAL DEFAULT 0.0,
                    win_rate REAL DEFAULT 0.0,
                    avg_profit REAL DEFAULT 0.0,
                    max_drawdown REAL DEFAULT 0.0,
                    balance REAL,
                    equity REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # AI Predictions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS ai_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    actual_direction TEXT,
                    actual_profit REAL,
                    was_correct INTEGER,
                    timestamp TIMESTAMP NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Metrics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    metric_type TEXT,
                    timestamp TIMESTAMP NOT NULL,
                    metadata TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Signals table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    quality_score INTEGER NOT NULL,
                    entry_type TEXT,
                    ai_direction TEXT,
                    ai_confidence REAL,
                    structure TEXT,
                    zones TEXT,
                    executed INTEGER DEFAULT 0,
                    timestamp TIMESTAMP NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create indexes
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_ticket ON trades(ticket)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_entry_time ON trades(entry_time)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_statistics_date ON statistics(date)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_ai_predictions_timestamp ON ai_predictions(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_metrics_timestamp ON metrics(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_signals_timestamp ON signals(timestamp)")
            
            conn.commit()
            logger.info("Database initialized successfully")
    
    def insert_trade(self, trade_data: Dict) -> int:
        """
        Insert trade record
        
        Args:
            trade_data: Trade data dictionary
            
        Returns:
            Inserted row ID
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO trades (
                    ticket, symbol, direction, entry_price, exit_price,
                    sl, tp, lot_size, profit, entry_time, exit_time,
                    exit_reason, entry_type, quality_score,
                    ai_direction, ai_confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade_data.get('ticket'),
                trade_data.get('symbol'),
                trade_data.get('direction'),
                trade_data.get('entry_price'),
                trade_data.get('exit_price'),
                trade_data.get('sl'),
                trade_data.get('tp'),
                trade_data.get('lot_size'),
                trade_data.get('profit'),
                trade_data.get('entry_time'),
                trade_data.get('exit_time'),
                trade_data.get('exit_reason'),
                trade_data.get('entry_type'),
                trade_data.get('quality_score'),
                trade_data.get('ai_direction'),
                trade_data.get('ai_confidence')
            ))
            return cursor.lastrowid
    
    def update_trade_exit(self, ticket: int, exit_data: Dict):
        """
        Update trade exit information
        
        Args:
            ticket: Trade ticket
            exit_data: Exit data dictionary
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE trades SET
                    exit_price = ?,
                    exit_time = ?,
                    exit_reason = ?,
                    profit = ?
                WHERE ticket = ?
            """, (
                exit_data.get('exit_price'),
                exit_data.get('exit_time'),
                exit_data.get('exit_reason'),
                exit_data.get('profit'),
                ticket
            ))
    
    def get_trades(
        self,
        symbol: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Dict]:
        """
        Get trades with filters
        
        Args:
            symbol: Filter by symbol
            start_date: Start date filter
            end_date: End date filter
            limit: Limit results
            
        Returns:
            List of trade dictionaries
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            query = "SELECT * FROM trades WHERE 1=1"
            params = []
            
            if symbol:
                query += " AND symbol = ?"
                params.append(symbol)
            
            if start_date:
                query += " AND entry_time >= ?"
                params.append(start_date.isoformat())
            
            if end_date:
                query += " AND entry_time <= ?"
                params.append(end_date.isoformat())
            
            query += " ORDER BY entry_time DESC"
            
            if limit:
                query += " LIMIT ?"
                params.append(limit)
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    
    def update_statistics(self, date: str, stats: Dict):
        """
        Update daily statistics
        
        Args:
            date: Date string (YYYY-MM-DD)
            stats: Statistics dictionary
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO statistics (
                    date, total_trades, winning_trades, losing_trades,
                    total_profit, win_rate, avg_profit, max_drawdown,
                    balance, equity, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (
                date,
                stats.get('total_trades', 0),
                stats.get('winning_trades', 0),
                stats.get('losing_trades', 0),
                stats.get('total_profit', 0.0),
                stats.get('win_rate', 0.0),
                stats.get('avg_profit', 0.0),
                stats.get('max_drawdown', 0.0),
                stats.get('balance'),
                stats.get('equity')
            ))
    
    def insert_ai_prediction(self, prediction: Dict):
        """Insert AI prediction record"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO ai_predictions (
                    symbol, direction, confidence, actual_direction,
                    actual_profit, was_correct, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                prediction.get('symbol'),
                prediction.get('direction'),
                prediction.get('confidence'),
                prediction.get('actual_direction'),
                prediction.get('actual_profit'),
                prediction.get('was_correct'),
                prediction.get('timestamp')
            ))
    
    def insert_metric(self, name: str, value: float, metric_type: str = "gauge", metadata: Optional[Dict] = None):
        """Insert metric record"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            metadata_json = json.dumps(metadata) if metadata else None
            cursor.execute("""
                INSERT INTO metrics (metric_name, metric_value, metric_type, timestamp, metadata)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP, ?)
            """, (name, value, metric_type, metadata_json))
    
    def insert_signal(self, signal: Dict):
        """Insert signal record"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            zones_json = json.dumps(signal.get('zones', [])) if signal.get('zones') else None
            cursor.execute("""
                INSERT INTO signals (
                    symbol, direction, quality_score, entry_type,
                    ai_direction, ai_confidence, structure, zones, executed, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                signal.get('symbol'),
                signal.get('direction'),
                signal.get('quality_score'),
                signal.get('entry_type'),
                signal.get('ai_direction'),
                signal.get('ai_confidence'),
                signal.get('structure'),
                zones_json,
                signal.get('executed', 0),
                signal.get('timestamp', datetime.now())
            ))
    
    def get_statistics(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> List[Dict]:
        """Get statistics with date range"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            query = "SELECT * FROM statistics WHERE 1=1"
            params = []
            
            if start_date:
                query += " AND date >= ?"
                params.append(start_date)
            
            if end_date:
                query += " AND date <= ?"
                params.append(end_date)
            
            query += " ORDER BY date DESC"
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    
    def get_metrics(
        self,
        metric_name: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Dict]:
        """Get metrics with filters"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            query = "SELECT * FROM metrics WHERE 1=1"
            params = []
            
            if metric_name:
                query += " AND metric_name = ?"
                params.append(metric_name)
            
            if start_time:
                query += " AND timestamp >= ?"
                params.append(start_time.isoformat())
            
            if end_time:
                query += " AND timestamp <= ?"
                params.append(end_time.isoformat())
            
            query += " ORDER BY timestamp DESC"
            
            if limit:
                query += " LIMIT ?"
                params.append(limit)
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    
    def migrate_from_json(self, json_file: str):
        """
        Migrate data from JSON file to database
        
        Args:
            json_file: Path to JSON file
        """
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            # Migrate trades
            if 'trades' in data:
                for trade in data['trades']:
                    try:
                        self.insert_trade(trade)
                    except Exception as e:
                        logger.warning(f"Failed to migrate trade {trade.get('ticket')}: {e}")
            
            # Migrate statistics
            if 'daily_stats' in data:
                for date, stats in data['daily_stats'].items():
                    try:
                        self.update_statistics(date, stats)
                    except Exception as e:
                        logger.warning(f"Failed to migrate stats for {date}: {e}")
            
            logger.info(f"Migration from {json_file} completed")
        except Exception as e:
            logger.error(f"Migration failed: {e}")


# Global database instance
_db_instance: Optional[TradingDatabase] = None


def get_database(db_path: str = "trading_bot.db") -> TradingDatabase:
    """Get global database instance"""
    global _db_instance
    if _db_instance is None:
        _db_instance = TradingDatabase(db_path)
    return _db_instance

