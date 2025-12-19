import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Area, AreaChart } from 'recharts'
import { generateWinRateData, generatePLTrendData, formatCurrency, formatPercent, getPLColor, getPercentColor } from '../utils/chartUtils'

function TradesCard({ data }) {
  if (!data?.stats) {
    return (
      <div className="bg-dark-card rounded-lg p-6 border border-dark-border animate-fade-in">
        <h2 className="text-xl font-semibold text-white mb-4">📈 Trading Stats</h2>
        <p className="text-gray-400">No data available</p>
      </div>
    )
  }

  const stats = data.stats
  const winRate = stats.win_rate || 0
  const dailyPnl = stats.daily_pnl || 0
  const wins = stats.wins || 0
  const losses = stats.losses || 0
  const totalTrades = wins + losses

  // Generate win rate trend data
  const dailyStats = stats.daily_stats || {}
  const winRateData = generateWinRateData(dailyStats)

  // Generate P/L trend data
  const tradeHistory = data?.stats?.recent_trades || []
  const plTrendData = generatePLTrendData(tradeHistory)

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border animate-fade-in hover:border-blue-500/50 transition-all">
      <h2 className="text-xl font-semibold text-white mb-4">📈 Trading Stats</h2>
      
      <div className="space-y-4">
        {/* Win Rate Display */}
        <div className="p-4 bg-dark-bg rounded-lg border border-dark-border">
          <div className="flex justify-between items-center mb-3">
            <span className="text-gray-400">Win Rate</span>
            <span className={`text-3xl font-bold animate-number ${
              winRate >= 60 ? 'text-green-400' : winRate >= 50 ? 'text-yellow-400' : 'text-red-400'
            }`}>
              {formatPercent(winRate)}
            </span>
          </div>
          
          {/* Win Rate Progress Bar */}
          <div className="w-full h-3 bg-dark-card rounded-full overflow-hidden mb-2">
            <div
              className={`h-full transition-all ${
                winRate >= 60 ? 'bg-green-500' : winRate >= 50 ? 'bg-yellow-500' : 'bg-red-500'
              }`}
              style={{ width: `${Math.min(winRate, 100)}%` }}
            />
          </div>
          
          {/* Wins/Losses Breakdown */}
          <div className="flex justify-between text-sm">
            <div className="flex items-center gap-2">
              <div className="w-3 h-3 bg-green-500 rounded-full"></div>
              <span className="text-gray-400">Wins: </span>
              <span className="text-green-400 font-semibold">{wins}</span>
            </div>
            <div className="flex items-center gap-2">
              <div className="w-3 h-3 bg-red-500 rounded-full"></div>
              <span className="text-gray-400">Losses: </span>
              <span className="text-red-400 font-semibold">{losses}</span>
            </div>
          </div>
        </div>

        {/* Win Rate Trend Chart */}
        {winRateData.length > 0 && (
          <div className="pt-2 border-t border-dark-border">
            <div className="text-sm text-gray-400 mb-2">Win Rate Trend (14 Days)</div>
            <div className="h-24">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={winRateData}>
                  <defs>
                    <linearGradient id="winRateGradient" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor={getPercentColor(winRate, { good: 60, ok: 50 })} stopOpacity={0.3}/>
                      <stop offset="95%" stopColor={getPercentColor(winRate, { good: 60, ok: 50 })} stopOpacity={0}/>
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                  <XAxis 
                    dataKey="date" 
                    stroke="#94a3b8"
                    fontSize={10}
                    tick={{ fill: '#94a3b8' }}
                  />
                  <YAxis 
                    stroke="#94a3b8"
                    fontSize={10}
                    tick={{ fill: '#94a3b8' }}
                    domain={[0, 100]}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#1e293b',
                      border: '1px solid #334155',
                      borderRadius: '8px',
                      color: '#e2e8f0'
                    }}
                    formatter={(value) => `${value.toFixed(1)}%`}
                  />
                  <Area 
                    type="monotone" 
                    dataKey="winRate" 
                    stroke={getPercentColor(winRate, { good: 60, ok: 50 })}
                    strokeWidth={2}
                    fill="url(#winRateGradient)"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {/* Daily P/L */}
        <div className="p-4 bg-dark-bg rounded-lg border border-dark-border">
          <div className="flex justify-between items-center mb-2">
            <span className="text-gray-400">Daily P/L</span>
            <span className={`text-2xl font-bold animate-number transition-colors ${
              dailyPnl >= 0 ? 'text-green-400' : 'text-red-400'
            }`}>
              {formatCurrency(dailyPnl)}
            </span>
          </div>
          
          {/* P/L Trend Chart */}
          {plTrendData.length > 0 && (
            <div className="h-20 mt-3">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={plTrendData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                  <XAxis 
                    dataKey="time" 
                    stroke="#94a3b8"
                    fontSize={9}
                    tick={{ fill: '#94a3b8' }}
                  />
                  <YAxis 
                    stroke="#94a3b8"
                    fontSize={9}
                    tick={{ fill: '#94a3b8' }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#1e293b',
                      border: '1px solid #334155',
                      borderRadius: '8px',
                      color: '#e2e8f0'
                    }}
                    formatter={(value) => formatCurrency(value)}
                  />
                  <Line 
                    type="monotone" 
                    dataKey="pl" 
                    stroke={getPLColor(dailyPnl)}
                    strokeWidth={2}
                    dot={false}
                    activeDot={{ r: 3 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
        
        {/* Additional Stats */}
        <div className="pt-2 border-t border-dark-border space-y-2">
          {stats.check_count !== undefined && (
            <div className="flex justify-between items-center">
              <span className="text-gray-400">Total Checks</span>
              <span className="text-gray-300 font-semibold">{stats.check_count.toLocaleString()}</span>
            </div>
          )}
          {totalTrades > 0 && (
            <div className="flex justify-between items-center">
              <span className="text-gray-400">Total Trades</span>
              <span className="text-white font-semibold">{totalTrades}</span>
            </div>
          )}
          {stats.starting_balance && (
            <div className="flex justify-between items-center">
              <span className="text-gray-400">Starting Balance</span>
              <span className="text-white font-semibold">{formatCurrency(stats.starting_balance)}</span>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default TradesCard

