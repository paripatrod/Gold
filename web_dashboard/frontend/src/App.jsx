import { useState, useEffect } from 'react'
import axios from 'axios'
import AccountCard from './components/AccountCard'
import MarketCard from './components/MarketCard'
import AICard from './components/AICard'
import TradesCard from './components/TradesCard'
import PositionsCard from './components/PositionsCard'
import SignalsCard from './components/SignalsCard'
import StatsCard from './components/StatsCard'
import { formatCurrency, formatPercent } from './utils/chartUtils'

function App() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [wsConnected, setWsConnected] = useState(false)

  useEffect(() => {
    // Initial data fetch
    fetchData()

    let ws = null
    let pollInterval = null
    let reconnectTimeout = null

    // WebSocket connection function
    const connectWebSocket = () => {
      try {
        ws = new WebSocket('ws://localhost:8000/ws')
        
        ws.onopen = () => {
          console.log('WebSocket connected')
          setWsConnected(true)
          setError(null)
        }

        ws.onmessage = (event) => {
          try {
            const newData = JSON.parse(event.data)
            setData(newData)
            setLoading(false)
            setError(null)
          } catch (e) {
            console.error('Error parsing WebSocket message:', e)
          }
        }

        ws.onerror = (error) => {
          console.error('WebSocket error:', error)
          setWsConnected(false)
          // Don't set error here, let it fallback to polling
        }

        ws.onclose = (event) => {
          console.log('WebSocket disconnected', event.code, event.reason)
          setWsConnected(false)
          
          // Only try to reconnect if it wasn't a clean close
          if (event.code !== 1000) {
            reconnectTimeout = setTimeout(() => {
              console.log('Attempting to reconnect WebSocket...')
              connectWebSocket()
            }, 3000)
          }
        }
      } catch (e) {
        console.error('Error creating WebSocket:', e)
        setWsConnected(false)
      }
    }

    // Try to connect WebSocket
    connectWebSocket()

    // Fallback: HTTP polling every 5 seconds
    pollInterval = setInterval(() => {
      fetchData()
    }, 5000)

    return () => {
      if (ws) {
        ws.close()
      }
      if (pollInterval) {
        clearInterval(pollInterval)
      }
      if (reconnectTimeout) {
        clearTimeout(reconnectTimeout)
      }
    }
  }, []) // Empty dependency array - only run once

  const fetchData = async () => {
    try {
      const response = await axios.get('/api/dashboard')
      setData(response.data)
      setLoading(false)
      setError(null)
    } catch (err) {
      console.error('Error fetching data:', err)
      setError('Failed to connect to backend. Make sure the bot is running and FastAPI server is started.')
      setLoading(false)
    }
  }

  if (loading && !data) {
    return (
      <div className="min-h-screen bg-dark-bg flex items-center justify-center">
        <div className="text-center">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-500 mx-auto mb-4"></div>
          <p className="text-gray-400">Loading dashboard...</p>
        </div>
      </div>
    )
  }

  if (error && !data) {
    return (
      <div className="min-h-screen bg-dark-bg flex items-center justify-center">
        <div className="text-center max-w-md">
          <div className="text-red-500 text-6xl mb-4">⚠️</div>
          <h1 className="text-2xl font-bold text-white mb-2">Connection Error</h1>
          <p className="text-gray-400 mb-4">{error}</p>
          <button
            onClick={fetchData}
            className="px-4 py-2 bg-blue-600 hover:bg-blue-700 rounded-lg text-white transition-colors"
          >
            Retry
          </button>
        </div>
      </div>
    )
  }

  const account = data?.account || {}
  const profit = account.profit || 0
  const winRate = data?.stats?.win_rate || 0
  const equity = account.equity || account.balance || 0

  return (
    <div className="min-h-screen bg-dark-bg">
      {/* Top Header Bar with Key Metrics */}
      <div className="bg-dark-card border-b border-dark-border sticky top-0 z-10 shadow-lg">
        <div className="container mx-auto px-4 py-3">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-4">
              <h1 className="text-2xl font-bold text-white">
                ⚡ Gold SMC AI Bot
              </h1>
              <div className={`flex items-center gap-2 text-sm ${wsConnected ? 'text-green-400' : 'text-yellow-400'}`}>
                <div className={`w-2 h-2 rounded-full ${wsConnected ? 'bg-green-400 animate-pulse' : 'bg-yellow-400'}`}></div>
                <span>{wsConnected ? 'Live' : 'Polling'}</span>
              </div>
            </div>
            
            {/* Key Metrics Bar */}
            <div className="flex flex-wrap items-center gap-6">
              <div className="text-center">
                <div className="text-xs text-gray-400 mb-1">Balance</div>
                <div className="text-lg font-bold text-white animate-number">
                  {formatCurrency(account.balance || 0)}
                </div>
              </div>
              <div className="text-center">
                <div className="text-xs text-gray-400 mb-1">Equity</div>
                <div className="text-lg font-bold text-white animate-number">
                  {formatCurrency(equity)}
                </div>
              </div>
              <div className="text-center">
                <div className="text-xs text-gray-400 mb-1">Floating P/L</div>
                <div className={`text-lg font-bold animate-number ${profit >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                  {formatCurrency(profit)}
                </div>
              </div>
              <div className="text-center">
                <div className="text-xs text-gray-400 mb-1">Win Rate</div>
                <div className={`text-lg font-bold animate-number ${
                  winRate >= 60 ? 'text-green-400' : winRate >= 50 ? 'text-yellow-400' : 'text-red-400'
                }`}>
                  {formatPercent(winRate)}
                </div>
              </div>
              {data?.timestamp && (
                <div className="text-center">
                  <div className="text-xs text-gray-400 mb-1">Last Update</div>
                  <div className="text-sm text-gray-500">
                    {new Date(data.timestamp).toLocaleTimeString()}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Main Content */}
      <div className="container mx-auto px-4 py-6">
        {/* Main Grid - Three Column Layout */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 mb-4">
          {/* Left Column - Market Data */}
          <div className="lg:col-span-4 space-y-4">
            <MarketCard data={data} />
          </div>

          {/* Center Column - AI, Signals, Positions */}
          <div className="lg:col-span-4 space-y-4">
            <AICard data={data} />
            <SignalsCard data={data} />
            <PositionsCard data={data} />
          </div>

          {/* Right Column - Account, Trades, Stats */}
          <div className="lg:col-span-4 space-y-4">
            <AccountCard data={data} />
            <TradesCard data={data} />
          </div>
        </div>

        {/* Bottom Section - Detailed Statistics */}
        <div className="mt-4">
          <StatsCard data={data} />
        </div>

        {error && (
          <div className="mt-4 p-4 bg-yellow-900/20 border border-yellow-700 rounded-lg text-yellow-400 animate-slide-down">
            Warning: {error}
          </div>
        )}
      </div>
    </div>
  )
}

export default App

