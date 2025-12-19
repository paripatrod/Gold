"""
FastAPI Backend for Web Dashboard
"""
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import asyncio
import json
from typing import List
from datetime import datetime
import uvicorn

from data_reader import (
    get_account_data,
    get_market_data,
    get_positions_data,
    get_trading_stats,
    get_trade_history,
    get_dashboard_data,
    read_dashboard_export,
    calculate_drawdown
)

app = FastAPI(title="Trading Bot Dashboard API")

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# WebSocket connections
active_connections: List[WebSocket] = []


async def broadcast_update(data: dict):
    """Broadcast data to all connected WebSocket clients"""
    if active_connections:
        message = json.dumps(data)
        disconnected = []
        for connection in active_connections:
            try:
                await connection.send_text(message)
            except Exception as e:
                print(f"Error sending to client: {e}")
                disconnected.append(connection)
        
        # Remove disconnected clients
        for conn in disconnected:
            if conn in active_connections:
                active_connections.remove(conn)


@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "Trading Bot Dashboard API", "status": "running"}


@app.get("/api/account")
async def get_account():
    """Get account information"""
    account = get_account_data()
    if not account:
        return JSONResponse(
            status_code=503,
            content={"error": "MT5 not connected or account info unavailable"}
        )
    
    # Calculate drawdown
    drawdown = calculate_drawdown(account.get('balance', 0), account.get('equity', 0))
    account['drawdown'] = drawdown
    
    return account


@app.get("/api/market")
async def get_market():
    """Get market data"""
    market = get_market_data()
    if not market:
        return JSONResponse(
            status_code=503,
            content={"error": "MT5 not connected or market data unavailable"}
        )
    
    # Try to get additional data from dashboard export
    export_data = read_dashboard_export()
    market_data = export_data.get('market', {})
    
    # Merge with real-time data
    market.update({
        'rsi': market_data.get('rsi', 0),
        'atr': market_data.get('atr', 0),
        'adx': market_data.get('adx', 0),
        'atr_z': market_data.get('atr_z', 0),
        'pd_zone': market_data.get('pd_zone', 'N/A'),
        'structure': market_data.get('structure', 'N/A'),
        'trend_status': market_data.get('trend_status', 'NORMAL')
    })
    
    return market


@app.get("/api/ai")
async def get_ai():
    """Get AI prediction data"""
    export_data = read_dashboard_export()
    ai_data = export_data.get('ai', {})
    
    if not ai_data:
        return {
            'direction': 'NEUTRAL',
            'confidence': 0.0,
            'trained': False,
            'models': {},
            'regime': 'UNKNOWN'
        }
    
    return ai_data


@app.get("/api/regime")
async def get_regime():
    """Get advanced regime detection data"""
    export_data = read_dashboard_export()
    
    # Try to get regime info from AI data
    ai_data = export_data.get('ai', {})
    regime_info = ai_data.get('regime_info', {})
    
    if not regime_info:
        # Fallback to basic regime
        regime = ai_data.get('regime', 'UNKNOWN')
        return {
            'regime': regime,
            'confidence': 0.5,
            'regime_probabilities': {},
            'transition_prediction': None,
            'multi_timeframe_consensus': None,
            'strategy_adjustments': None
        }
    
    return regime_info


@app.get("/api/trades")
async def get_trades():
    """Get trading statistics"""
    stats = get_trading_stats()
    history = get_trade_history(limit=100)
    
    return {
        'stats': stats,
        'recent_trades': history
    }


@app.get("/api/positions")
async def get_positions():
    """Get open positions"""
    positions = get_positions_data()
    return {'positions': positions, 'count': len(positions)}


@app.get("/api/signals")
async def get_signals():
    """Get current signals"""
    export_data = read_dashboard_export()
    signal = export_data.get('signal', None)
    
    return {'signal': signal}


@app.get("/api/stats")
async def get_stats():
    """Get comprehensive statistics"""
    export_data = read_dashboard_export()
    
    stats = get_trading_stats()
    entry_type_stats = export_data.get('entry_type_stats', [])
    martingale_info = export_data.get('martingale_info', None)
    
    return {
        'trading_stats': stats,
        'entry_type_stats': entry_type_stats,
        'martingale': martingale_info,
        'advanced_info': export_data.get('advanced_info', {})
    }


@app.get("/api/dashboard")
async def get_dashboard():
    """Get all dashboard data in one call"""
    try:
        # Try to get from exported data first (more complete)
        export_data = read_dashboard_export()
        
        if export_data and export_data.get('timestamp'):
            try:
                # Merge with real-time MT5 data
                account = get_account_data()
                market = get_market_data()
                positions = get_positions_data()
                
                # Update with real-time data
                if account:
                    export_data['account'] = account
                    # Calculate drawdown
                    export_data['account']['drawdown'] = calculate_drawdown(
                        account.get('balance', 0),
                        account.get('equity', 0)
                    )
                
                if market:
                    if 'market' not in export_data:
                        export_data['market'] = {}
                    export_data['market'].update(market)
                
                if positions is not None:
                    export_data['positions'] = positions
                    
            except Exception as e:
                print(f"Warning: Could not merge real-time MT5 data: {e}")
                # Continue with exported data only
            
            return export_data
        
        # Fallback to basic data
        return get_dashboard_data()
        
    except Exception as e:
        print(f"Error getting dashboard data: {e}")
        import traceback
        traceback.print_exc()
        # Return minimal data structure to prevent frontend errors
        return {
            'timestamp': datetime.now().isoformat(),
            'account': {},
            'market': {},
            'ai': {'direction': 'NEUTRAL', 'confidence': 0.0, 'trained': False},
            'positions': [],
            'signal': None,
            'stats': {},
            'error': str(e)
        }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time updates"""
    await websocket.accept()
    active_connections.append(websocket)
    
    try:
        # Send initial data
        try:
            data = await get_dashboard_async()
            await websocket.send_json(data)
        except Exception as e:
            print(f"Error sending initial data: {e}")
            await websocket.send_json({"error": "Failed to load initial data"})
        
        # Keep connection alive and send updates
        while True:
            await asyncio.sleep(2)  # Update every 2 seconds
            
            try:
                # Check if connection is still open
                try:
                    data = await get_dashboard_async()
                    await websocket.send_json(data)
                except Exception as e:
                    # If it's a connection error, break the loop
                    if "connection" in str(e).lower() or "closed" in str(e).lower():
                        break
                    # Otherwise, log and continue
                    print(f"Error in WebSocket update: {e}")
                    # Send error message to client
                    try:
                        await websocket.send_json({"error": "Update failed", "message": str(e)})
                    except:
                        break  # Connection is closed
            except WebSocketDisconnect:
                break
            except Exception as e:
                print(f"WebSocket update error: {e}")
                # Try to continue, but if connection is broken, break
                try:
                    await websocket.send_json({"error": "Update error"})
                except:
                    break
                
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        if websocket in active_connections:
            active_connections.remove(websocket)


# Helper function for async get_dashboard
async def get_dashboard_async():
    """Async wrapper for dashboard data"""
    import concurrent.futures
    loop = asyncio.get_event_loop()
    with concurrent.futures.ThreadPoolExecutor() as executor:
        return await loop.run_in_executor(executor, get_dashboard_data)


if __name__ == "__main__":
    print("🚀 Starting FastAPI server on http://localhost:8000")
    print("📊 Dashboard API ready!")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

