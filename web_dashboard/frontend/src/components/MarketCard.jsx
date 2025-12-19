import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Area, AreaChart } from 'recharts'
import { generatePriceChartData, getRSIColor, formatNumber } from '../utils/chartUtils'

function MarketCard({ data }) {
  if (!data?.market) {
    return (
      <div className="bg-dark-card rounded-lg p-6 border border-dark-border animate-fade-in">
        <h2 className="text-xl font-semibold text-white mb-4">📊 Market</h2>
        <p className="text-gray-400">No data available</p>
      </div>
    )
  }

  const market = data.market
  const currentPrice = market.bid || 0
  const tradeHistory = data?.stats?.recent_trades || []
  const priceData = generatePriceChartData(tradeHistory, currentPrice)

  const getTrendStatusColor = (status) => {
    if (!status) return 'text-gray-400'
    if (status.includes('UP') || status.includes('BULL')) return 'text-green-400'
    if (status.includes('DOWN') || status.includes('BEAR')) return 'text-red-400'
    if (status.includes('VOLATILE') || status.includes('HIGH')) return 'text-yellow-400'
    return 'text-blue-400'
  }

  const getZoneColor = (zone) => {
    if (!zone) return 'text-gray-400'
    if (zone.includes('DISCOUNT')) return 'text-green-400'
    if (zone.includes('PREMIUM')) return 'text-red-400'
    return 'text-yellow-400'
  }

  const rsi = market.rsi || 50
  const rsiColor = getRSIColor(rsi)
  const priceChange = priceData.length > 1 
    ? ((priceData[priceData.length - 1].price - priceData[0].price) / priceData[0].price * 100)
    : 0

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border animate-fade-in hover:border-blue-500/50 transition-all">
      <h2 className="text-xl font-semibold text-white mb-4 flex items-center justify-between">
        <span>📊 Market</span>
        <span className="text-sm font-normal text-gray-400">{market.symbol || 'XAUUSD'}</span>
      </h2>
      
      {/* Price Display with Trend */}
      <div className="mb-4 p-4 bg-dark-bg rounded-lg border border-dark-border">
        <div className="flex items-baseline justify-between mb-2">
          <div>
            <div className="text-xs text-gray-400 mb-1">Current Price</div>
            <div className="text-2xl font-bold text-white">
              {formatNumber(currentPrice, 2)}
            </div>
          </div>
          {priceChange !== 0 && (
            <div className={`text-lg font-semibold flex items-center gap-1 ${
              priceChange >= 0 ? 'text-green-400' : 'text-red-400'
            }`}>
              {priceChange >= 0 ? '↑' : '↓'} {Math.abs(priceChange).toFixed(2)}%
            </div>
          )}
        </div>
        
        {/* Mini Price Chart */}
        {priceData.length > 1 && (
          <div className="h-20 mt-2">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={priceData}>
                <defs>
                  <linearGradient id="priceGradient" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor={priceChange >= 0 ? '#22c55e' : '#ef4444'} stopOpacity={0.3}/>
                    <stop offset="95%" stopColor={priceChange >= 0 ? '#22c55e' : '#ef4444'} stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <Area 
                  type="monotone" 
                  dataKey="price" 
                  stroke={priceChange >= 0 ? '#22c55e' : '#ef4444'}
                  strokeWidth={2}
                  fill="url(#priceGradient)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
      
      <div className="space-y-3">
        {/* Bid/Ask Spread */}
        <div className="grid grid-cols-2 gap-3">
          <div className="p-3 bg-dark-bg rounded-lg border border-dark-border">
            <div className="text-xs text-gray-400 mb-1">Bid</div>
            <div className="text-lg font-semibold text-red-400">
              {formatNumber(market.bid, 2)}
            </div>
          </div>
          <div className="p-3 bg-dark-bg rounded-lg border border-dark-border">
            <div className="text-xs text-gray-400 mb-1">Ask</div>
            <div className="text-lg font-semibold text-green-400">
              {formatNumber(market.ask, 2)}
            </div>
          </div>
        </div>
        
        <div className="flex justify-between items-center p-2 bg-dark-bg rounded">
          <span className="text-gray-400 text-sm">Spread</span>
          <span className="text-gray-300 font-semibold">{formatNumber(market.spread, 2)}</span>
        </div>
        
        <div className="pt-2 border-t border-dark-border space-y-3">
          {/* RSI with Visual Indicator */}
          <div>
            <div className="flex justify-between items-center mb-2">
              <span className="text-gray-400">RSI</span>
              <span className={`font-bold text-lg ${rsiColor}`}>
                {formatNumber(rsi, 1)}
              </span>
            </div>
            <div className="w-full h-2 bg-dark-bg rounded-full overflow-hidden">
              <div 
                className={`h-full transition-all ${rsiColor.replace('text-', 'bg-')}`}
                style={{ 
                  width: `${Math.min(Math.max(rsi, 0), 100)}%`,
                  backgroundColor: rsi > 70 ? '#ef4444' : rsi < 30 ? '#22c55e' : '#94a3b8'
                }}
              />
            </div>
            <div className="flex justify-between text-xs text-gray-500 mt-1">
              <span>Oversold</span>
              <span>Overbought</span>
            </div>
          </div>
          
          {/* ATR and ADX */}
          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="text-xs text-gray-400 mb-1">ATR</div>
              <div className="text-white font-semibold">{formatNumber(market.atr, 2)}</div>
            </div>
            <div>
              <div className="text-xs text-gray-400 mb-1">ADX</div>
              <div className="text-white font-semibold">{formatNumber(market.adx, 1)}</div>
            </div>
          </div>
          
          {/* Zone and Structure */}
          <div className="pt-2 border-t border-dark-border space-y-2">
            <div className="flex justify-between items-center">
              <span className="text-gray-400">Zone</span>
              <span className={`px-2 py-1 rounded text-sm font-semibold ${
                market.pd_zone?.includes('DISCOUNT') ? 'bg-green-500/20 text-green-400' :
                market.pd_zone?.includes('PREMIUM') ? 'bg-red-500/20 text-red-400' :
                'bg-yellow-500/20 text-yellow-400'
              }`}>
                {market.pd_zone || 'N/A'}
              </span>
            </div>
            
            <div className="flex justify-between items-center">
              <span className="text-gray-400">Structure</span>
              <span className="text-blue-400 text-sm">{market.structure || 'N/A'}</span>
            </div>
            
            {market.trend_status && (
              <div className="flex justify-between items-center pt-2 border-t border-dark-border">
                <span className="text-gray-400">Trend</span>
                <span className={`px-2 py-1 rounded text-sm font-semibold ${getTrendStatusColor(market.trend_status)}`}>
                  {market.trend_status.replace(/_/g, ' ')}
                </span>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}

export default MarketCard

