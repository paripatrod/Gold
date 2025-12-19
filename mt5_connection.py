"""
MT5 Connection & Recovery Module
================================
MT5 connection management with auto-recovery mechanism
"""

import logging
import time
import threading
from typing import Dict, Tuple, Optional
from datetime import datetime
import MetaTrader5 as mt5
import pandas as pd

logger = logging.getLogger(__name__)

# Candle cache to reduce MT5 I/O burst in tight loops
_CANDLE_CACHE = {}
_CACHE_TTL_SECONDS = 0.5


class MT5ConnectionManager:
    """
    MT5 Connection Manager with Auto-Recovery
    - Monitors connection health
    - Auto-reconnects on disconnect
    - Retry logic for operations
    """
    
    def __init__(self, health_check_interval: int = 30):
        """
        Initialize MT5 Connection Manager
        
        Args:
            health_check_interval: Health check interval in seconds (default: 30)
        """
        self.health_check_interval = health_check_interval
        self.last_health_check = 0
        self.connection_retries = 0
        self.max_retries = 5
        self.retry_delay = 5  # seconds
        self.is_connected = False
        self._health_check_thread = None
        self._stop_health_check = False
    
    def connect(self, retry: bool = True) -> bool:
        """
        Connect to MT5 with retry logic
        
        Args:
            retry: Whether to retry on failure
            
        Returns:
            True if connected successfully, False otherwise
        """
        try:
            if not mt5.initialize():
                error = mt5.last_error()
                logger.error(f"MT5 initialize failed: {error}")
                if retry and self.connection_retries < self.max_retries:
                    self.connection_retries += 1
                    logger.info(f"Retrying connection ({self.connection_retries}/{self.max_retries}) in {self.retry_delay}s...")
                    time.sleep(self.retry_delay)
                    return self.connect(retry=True)
                return False
            
            # Verify connection by getting account info
            account_info = mt5.account_info()
            if account_info is None:
                logger.error("Failed to get account info after initialization")
                mt5.shutdown()
                if retry and self.connection_retries < self.max_retries:
                    self.connection_retries += 1
                    logger.info(f"Retrying connection ({self.connection_retries}/{self.max_retries}) in {self.retry_delay}s...")
                    time.sleep(self.retry_delay)
                    return self.connect(retry=True)
                return False
            
            self.is_connected = True
            self.connection_retries = 0
            logger.info(f"✅ Connected to MT5")
            logger.info(f"   Account: {account_info.login}")
            logger.info(f"   Balance: ${account_info.balance:.2f}")
            logger.info(f"   Leverage: 1:{account_info.leverage}")
            logger.info(f"   Server: {account_info.server}")
            
            # Start health check thread
            self.start_health_check()
            
            return True
            
        except Exception as e:
            logger.error(f"Exception during MT5 connection: {e}", exc_info=True)
            if retry and self.connection_retries < self.max_retries:
                self.connection_retries += 1
                logger.info(f"Retrying connection ({self.connection_retries}/{self.max_retries}) in {self.retry_delay}s...")
                time.sleep(self.retry_delay)
                return self.connect(retry=True)
            return False
    
    def disconnect(self):
        """Disconnect from MT5"""
        self.stop_health_check()
        try:
            mt5.shutdown()
            self.is_connected = False
            logger.info("Disconnected from MT5")
        except Exception as e:
            logger.error(f"Error disconnecting from MT5: {e}")
    
    def ensure_connected(self) -> bool:
        """
        Ensure MT5 is connected, reconnect if needed
        
        Returns:
            True if connected, False otherwise
        """
        if self.is_connected:
            # Quick check: try to get account info
            try:
                account_info = mt5.account_info()
                if account_info is not None:
                    return True
            except Exception as e:
                logger.warning(f"MT5 health check failed: {e}")
            
            # Connection lost, mark as disconnected
            self.is_connected = False
            logger.warning("MT5 connection lost, attempting to reconnect...")
        
        # Attempt to reconnect
        return self.connect(retry=True)
    
    def start_health_check(self):
        """Start background health check thread"""
        if self._health_check_thread is None or not self._health_check_thread.is_alive():
            self._stop_health_check = False
            self._health_check_thread = threading.Thread(target=self._health_check_loop, daemon=True)
            self._health_check_thread.start()
            logger.debug("MT5 health check thread started")
    
    def stop_health_check(self):
        """Stop health check thread"""
        self._stop_health_check = True
        if self._health_check_thread and self._health_check_thread.is_alive():
            self._health_check_thread.join(timeout=2)
    
    def _health_check_loop(self):
        """Background health check loop"""
        while not self._stop_health_check:
            try:
                time.sleep(self.health_check_interval)
                if self._stop_health_check:
                    break
                
                # Check connection
                account_info = mt5.account_info()
                if account_info is None:
                    logger.warning("MT5 health check failed: account_info is None")
                    self.is_connected = False
                    # Attempt reconnect
                    self.ensure_connected()
                else:
                    self.is_connected = True
                    self.last_health_check = time.time()
                    
            except Exception as e:
                logger.error(f"Health check error: {e}")
                self.is_connected = False
                # Attempt reconnect
                self.ensure_connected()


# Global connection manager instance
_connection_manager: Optional[MT5ConnectionManager] = None


def get_connection_manager() -> MT5ConnectionManager:
    """Get or create global connection manager"""
    global _connection_manager
    if _connection_manager is None:
        _connection_manager = MT5ConnectionManager()
    return _connection_manager


def connect_mt5() -> bool:
    """
    Connect to MT5 (with initialization of trackers)
    
    Note: This function also initializes global trackers.
    For pure connection, use get_connection_manager().connect()
    
    Returns:
        True if connected successfully, False otherwise
    """
    manager = get_connection_manager()
    return manager.connect(retry=True)


def ensure_mt5_connected() -> bool:
    """
    Ensure MT5 is connected, reconnect if needed
    
    Returns:
        True if connected, False otherwise
    """
    manager = get_connection_manager()
    return manager.ensure_connected()


def get_account_info() -> Dict:
    """
    Get account information with error handling
    
    Returns:
        Dictionary with account info, or empty dict on error
    """
    try:
        if not ensure_mt5_connected():
            logger.error("Cannot get account info: MT5 not connected")
            return {}
        
        account = mt5.account_info()
        if account is None:
            logger.warning("mt5.account_info() returned None")
            # Try to reconnect
            if ensure_mt5_connected():
                account = mt5.account_info()
                if account is None:
                    return {}
            else:
                return {}
        
        return {
            'balance': account.balance,
            'equity': account.equity,
            'margin': account.margin,
            'free_margin': account.margin_free,
            'margin_level': account.margin_level if account.margin > 0 else 0,
            'profit': account.profit,
            'leverage': account.leverage,
            'login': account.login,
            'server': account.server
        }
    except Exception as e:
        logger.error(f"Error getting account info: {e}", exc_info=True)
        return {}


def get_symbol_info(symbol: str):
    """
    Get symbol information with error handling
    
    Args:
        symbol: Symbol name
        
    Returns:
        Symbol info object or None on error
    """
    try:
        if not ensure_mt5_connected():
            logger.error(f"Cannot get symbol info for {symbol}: MT5 not connected")
            return None
        
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            logger.warning(f"mt5.symbol_info({symbol}) returned None")
            # Try to reconnect
            if ensure_mt5_connected():
                symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                return None
        
        # Ensure symbol is visible
        if not symbol_info.visible:
            if not mt5.symbol_select(symbol, True):
                logger.warning(f"Failed to select symbol {symbol}")
                return None
        
        return symbol_info
    except Exception as e:
        logger.error(f"Error getting symbol info for {symbol}: {e}", exc_info=True)
        return None


def get_candles(symbol: str, timeframe: int, count: int = 500) -> Optional[pd.DataFrame]:
    """
    Get candles with caching and error handling
    
    Args:
        symbol: Symbol name
        timeframe: MT5 timeframe constant
        count: Number of candles to retrieve
        
    Returns:
        DataFrame with candles or None on error
    """
    try:
        if not ensure_mt5_connected():
            logger.error(f"Cannot get candles for {symbol}: MT5 not connected")
            return None
        
        # Check cache
        key = (symbol, timeframe, count)
        now_ts = time.time()
        if key in _CANDLE_CACHE:
            ts, cached = _CANDLE_CACHE[key]
            if now_ts - ts < _CACHE_TTL_SECONDS:
                return cached.copy()
        
        # Fetch from MT5
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            logger.warning(f"mt5.copy_rates_from_pos({symbol}, {timeframe}, 0, {count}) returned None or empty")
            # Try to reconnect and retry once
            if ensure_mt5_connected():
                rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
                if rates is None or len(rates) == 0:
                    return None
            else:
                return None
        
        # Convert to DataFrame
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        
        # Update cache
        _CANDLE_CACHE[key] = (now_ts, df)
        return df.copy()
        
    except Exception as e:
        logger.error(f"Error getting candles for {symbol}: {e}", exc_info=True)
        return None


def get_current_price(symbol: str) -> Tuple[float, float]:
    """
    Get current price (bid, ask) with error handling
    
    Args:
        symbol: Symbol name
        
    Returns:
        Tuple of (bid, ask) or (0.0, 0.0) on error
    """
    try:
        if not ensure_mt5_connected():
            logger.error(f"Cannot get current price for {symbol}: MT5 not connected")
            return 0.0, 0.0
        
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            logger.warning(f"mt5.symbol_info_tick({symbol}) returned None")
            # Try to reconnect and retry once
            if ensure_mt5_connected():
                tick = mt5.symbol_info_tick(symbol)
                if tick is None:
                    return 0.0, 0.0
            else:
                return 0.0, 0.0
        
        return tick.bid, tick.ask
        
    except Exception as e:
        logger.error(f"Error getting current price for {symbol}: {e}", exc_info=True)
        return 0.0, 0.0


def get_positions(symbol: str = None):
    """
    Get open positions with error handling
    
    Args:
        symbol: Symbol name (optional, None for all symbols)
        
    Returns:
        List of positions or empty list on error
    """
    try:
        if not ensure_mt5_connected():
            logger.error("Cannot get positions: MT5 not connected")
            return []
        
        positions = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
        if positions is None:
            error = mt5.last_error()
            logger.warning(f"mt5.positions_get() returned None: {error}")
            # Try to reconnect and retry once
            if ensure_mt5_connected():
                positions = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
                if positions is None:
                    return []
            else:
                return []
        
        return list(positions)
        
    except Exception as e:
        logger.error(f"Error getting positions: {e}", exc_info=True)
        return []


def safe_order_send(request: dict, max_retries: int = 3) -> Optional[object]:
    """
    Send order with retry logic and error handling
    
    Args:
        request: MT5 order request dictionary
        max_retries: Maximum number of retries
        
    Returns:
        MT5 order result or None on error
    """
    try:
        if not ensure_mt5_connected():
            logger.error("Cannot send order: MT5 not connected")
            return None
        
        for attempt in range(max_retries):
            try:
                result = mt5.order_send(request)
                
                if result is None:
                    logger.warning(f"mt5.order_send() returned None (attempt {attempt + 1}/{max_retries})")
                    error = mt5.last_error()
                    if error:
                        logger.warning(f"MT5 Error: {error[0]} - {error[1]}")
                    
                    # Try to reconnect before retry
                    if attempt < max_retries - 1:
                        if ensure_mt5_connected():
                            time.sleep(0.5)  # Brief delay before retry
                            continue
                    return None
                
                # Check retcode
                if result.retcode == mt5.TRADE_RETCODE_DONE:
                    return result
                else:
                    # Some retcodes are acceptable (e.g., 10030 for retry with different filling)
                    if result.retcode == 10030 and attempt < max_retries - 1:
                        logger.debug(f"Order retcode {result.retcode}, retrying with different filling...")
                        # Try different filling mode
                        if request.get('type_filling') == mt5.ORDER_FILLING_FOK:
                            request['type_filling'] = mt5.ORDER_FILLING_IOC
                        elif request.get('type_filling') == mt5.ORDER_FILLING_IOC:
                            request['type_filling'] = mt5.ORDER_FILLING_RETURN
                        time.sleep(0.5)
                        continue
                    else:
                        logger.warning(f"Order failed: retcode {result.retcode}, comment: {result.comment}")
                        return result
                        
            except Exception as e:
                logger.error(f"Exception during order_send (attempt {attempt + 1}/{max_retries}): {e}", exc_info=True)
                if attempt < max_retries - 1:
                    if ensure_mt5_connected():
                        time.sleep(0.5)
                        continue
                return None
        
        return None
        
    except Exception as e:
        logger.error(f"Error in safe_order_send: {e}", exc_info=True)
        return None


def get_history_deals(from_date: datetime, to_date: datetime, position: int = None):
    """
    Get history deals with error handling
    
    Args:
        from_date: Start date
        to_date: End date
        position: Position ticket (optional)
        
    Returns:
        List of deals or empty list on error
    """
    try:
        if not ensure_mt5_connected():
            logger.error("Cannot get history deals: MT5 not connected")
            return []
        
        deals = mt5.history_deals_get(from_date, to_date, position=position) if position else mt5.history_deals_get(from_date, to_date)
        if deals is None:
            error = mt5.last_error()
            logger.warning(f"mt5.history_deals_get() returned None: {error}")
            # Try to reconnect and retry once
            if ensure_mt5_connected():
                deals = mt5.history_deals_get(from_date, to_date, position=position) if position else mt5.history_deals_get(from_date, to_date)
                if deals is None:
                    return []
            else:
                return []
        
        return list(deals) if deals else []
        
    except Exception as e:
        logger.error(f"Error getting history deals: {e}", exc_info=True)
        return []

