import { useState, useEffect } from 'react'
import axios from 'axios'
import AccountCard from './components/AccountCard'
import MarketCard from './components/MarketCard'
import AICard from './components/AICard'
import TradesCard from './components/TradesCard'
import PositionsCard from './components/PositionsCard'
import SignalsCard from './components/SignalsCard'
import StatsCard from './components/StatsCard'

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
            className="px-4 py-2 bg-blue-600 hover:bg-blue-700 rounded-lg text-white"
          >
            Retry
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="min-h-screen bg-dark-bg p-4 md:p-6">
      {/* Header */}
      <div className="mb-6">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-3xl font-bold text-white mb-2">
              ⚡ Gold SMC AI Bot Dashboard
            </h1>
            <p className="text-gray-400 text-sm">
              Real-time trading monitor
            </p>
          </div>
          <div className="flex items-center gap-4">
            <div className={`flex items-center gap-2 ${wsConnected ? 'text-green-400' : 'text-yellow-400'}`}>
              <div className={`w-2 h-2 rounded-full ${wsConnected ? 'bg-green-400 animate-pulse' : 'bg-yellow-400'}`}></div>
              <span className="text-sm">{wsConnected ? 'Live' : 'Polling'}</span>
            </div>
            {data?.timestamp && (
              <span className="text-gray-500 text-sm">
                {new Date(data.timestamp).toLocaleTimeString()}
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Main Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        <AccountCard data={data} />
        <MarketCard data={data} />
        <AICard data={data} />
        <TradesCard data={data} />
        <PositionsCard data={data} />
        <SignalsCard data={data} />
        <StatsCard data={data} />
      </div>

      {error && (
        <div className="mt-4 p-4 bg-yellow-900/20 border border-yellow-700 rounded-lg text-yellow-400">
          Warning: {error}
        </div>
      )}
    </div>
  )
}

export default App

