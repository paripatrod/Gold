import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, PieChart, Pie, Legend } from 'recharts'
import { generateEntryTypeData, formatCurrency, formatPercent, getPercentColor } from '../utils/chartUtils'

function StatsCard({ data }) {
  const entryTypeStats = data?.entry_type_stats || []
  const martingale = data?.martingale_info
  const advanced = data?.advanced_info || {}

  const entryTypeData = generateEntryTypeData(entryTypeStats)

  // Prepare pressure data for pie chart
  const pressureData = []
  if (advanced.buy_pressure !== undefined) {
    pressureData.push({ name: 'Buy', value: advanced.buy_pressure * 100, fill: '#22c55e' })
  }
  if (advanced.sell_pressure !== undefined) {
    pressureData.push({ name: 'Sell', value: advanced.sell_pressure * 100, fill: '#ef4444' })
  }

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border animate-fade-in hover:border-blue-500/50 transition-all">
      <h2 className="text-xl font-semibold text-white mb-6">📊 Advanced Statistics</h2>
      
      <div className="grid grid-cols-1 lg:grid-cols-2 xl:grid-cols-3 gap-6">
        {/* Entry Type Performance Chart */}
        {entryTypeData.length > 0 && (
          <div className="lg:col-span-1">
            <h3 className="text-lg font-semibold text-white mb-4">Entry Type Performance</h3>
            <div className="h-64 mb-4">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={entryTypeData} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                  <XAxis type="number" stroke="#94a3b8" fontSize={10} tick={{ fill: '#94a3b8' }} />
                  <YAxis 
                    dataKey="name" 
                    type="category" 
                    stroke="#94a3b8" 
                    fontSize={10} 
                    tick={{ fill: '#94a3b8' }}
                    width={100}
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
                  <Bar dataKey="winRate" radius={[0, 4, 4, 0]}>
                    {entryTypeData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            
            {/* Entry Type Details */}
            <div className="space-y-2 max-h-48 overflow-y-auto">
              {entryTypeStats.map((stat, idx) => (
                <div
                  key={idx}
                  className="p-3 bg-dark-bg rounded border border-dark-border hover:border-blue-500/50 transition-all"
                >
                  <div className="text-sm font-semibold text-blue-400 mb-2">
                    {stat.description || stat.type}
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-xs">
                    <div>
                      <div className="text-gray-400">Win Rate</div>
                      <div className={`font-semibold ${
                        stat.win_rate >= 60 ? 'text-green-400' :
                        stat.win_rate >= 50 ? 'text-yellow-400' : 'text-red-400'
                      }`}>
                        {formatPercent(stat.win_rate)}
                      </div>
                    </div>
                    <div>
                      <div className="text-gray-400">Avg Profit</div>
                      <div className={`font-semibold ${
                        stat.avg_profit >= 0 ? 'text-green-400' : 'text-red-400'
                      }`}>
                        {formatCurrency(stat.avg_profit)}
                      </div>
                    </div>
                    <div>
                      <div className="text-gray-400">Trades</div>
                      <div className="text-white font-semibold">{stat.trades}</div>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Martingale Info */}
        {martingale && (
          <div className="lg:col-span-1">
            <h3 className="text-lg font-semibold text-white mb-4">🎯 Martingale Status</h3>
            <div className="p-4 bg-dark-bg rounded-lg border border-dark-border space-y-4">
              <div className="p-3 bg-dark-card rounded border border-dark-border">
                <div className="flex justify-between items-center mb-2">
                  <span className="text-gray-400">Mode</span>
                  <span className={`px-3 py-1 rounded-full text-sm font-bold ${
                    martingale.in_recovery 
                      ? 'bg-red-500/20 text-red-400 border border-red-500/30' 
                      : 'bg-green-500/20 text-green-400 border border-green-500/30'
                  }`}>
                    {martingale.in_recovery ? `RECOVERY (L${martingale.current_level})` : 'NORMAL'}
                  </span>
                </div>
                {martingale.in_recovery && (
                  <div className="w-full h-2 bg-dark-bg rounded-full overflow-hidden mt-2">
                    <div
                      className="h-full bg-red-500 transition-all"
                      style={{ width: `${(martingale.current_level / 5) * 100}%` }}
                    />
                  </div>
                )}
              </div>
              
              <div className="grid grid-cols-2 gap-3">
                <div className="p-3 bg-dark-card rounded border border-dark-border">
                  <div className="text-xs text-gray-400 mb-1">Next Lot</div>
                  <div className="text-white font-bold text-lg">{martingale.next_lot}</div>
                </div>
                <div className="p-3 bg-dark-card rounded border border-dark-border">
                  <div className="text-xs text-gray-400 mb-1">Multiplier</div>
                  <div className="text-white font-bold text-lg">{martingale.multiplier.toFixed(1)}x</div>
                </div>
              </div>
              
              <div className="p-3 bg-dark-card rounded border border-dark-border">
                <div className="flex justify-between items-center">
                  <span className="text-gray-400">Consecutive Losses</span>
                  <span className="text-red-400 font-bold text-xl">{martingale.consecutive_losses}</span>
                </div>
                <div className="w-full h-2 bg-dark-bg rounded-full overflow-hidden mt-2">
                  <div
                    className="h-full bg-red-500 transition-all"
                    style={{ width: `${Math.min((martingale.consecutive_losses / 5) * 100, 100)}%` }}
                  />
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Advanced Analysis */}
        {Object.keys(advanced).length > 0 && (
          <div className="lg:col-span-1">
            <h3 className="text-lg font-semibold text-white mb-4">🔬 Advanced Analysis</h3>
            <div className="space-y-4">
              {/* Pressure Chart */}
              {pressureData.length > 0 && (
                <div className="p-4 bg-dark-bg rounded-lg border border-dark-border">
                  <div className="text-sm text-gray-400 mb-3">Market Pressure</div>
                  <div className="h-32">
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie
                          data={pressureData}
                          cx="50%"
                          cy="50%"
                          innerRadius={30}
                          outerRadius={50}
                          paddingAngle={5}
                          dataKey="value"
                        >
                          {pressureData.map((entry, index) => (
                            <Cell key={`cell-${index}`} fill={entry.fill} />
                          ))}
                        </Pie>
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#1e293b',
                            border: '1px solid #334155',
                            borderRadius: '8px',
                            color: '#e2e8f0'
                          }}
                          formatter={(value) => `${value.toFixed(1)}%`}
                        />
                        <Legend />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
              
              {/* Advanced Metrics */}
              <div className="p-4 bg-dark-bg rounded-lg border border-dark-border space-y-3">
                {advanced.hurst !== undefined && (
                  <div className="p-3 bg-dark-card rounded border border-dark-border">
                    <div className="flex justify-between items-center">
                      <span className="text-gray-400">Hurst Exponent</span>
                      <div className="flex items-center gap-2">
                        <div className="w-24 h-2 bg-dark-bg rounded-full overflow-hidden">
                          <div
                            className={`h-full ${
                              advanced.hurst > 0.5 ? 'bg-green-500' : 
                              advanced.hurst < 0.5 ? 'bg-red-500' : 'bg-yellow-500'
                            }`}
                            style={{ width: `${advanced.hurst * 100}%` }}
                          />
                        </div>
                        <span className="text-white font-semibold min-w-[50px] text-right">
                          {advanced.hurst.toFixed(2)}
                        </span>
                      </div>
                    </div>
                  </div>
                )}
                
                {advanced.kelly_pct !== undefined && (
                  <div className="p-3 bg-dark-card rounded border border-dark-border">
                    <div className="flex justify-between items-center">
                      <span className="text-gray-400">Kelly Risk %</span>
                      <div className="flex items-center gap-2">
                        <div className="w-24 h-2 bg-dark-bg rounded-full overflow-hidden">
                          <div
                            className={`h-full ${
                              advanced.kelly_pct <= 2 ? 'bg-green-500' : 
                              advanced.kelly_pct <= 5 ? 'bg-yellow-500' : 'bg-red-500'
                            }`}
                            style={{ width: `${Math.min((advanced.kelly_pct / 10) * 100, 100)}%` }}
                          />
                        </div>
                        <span className={`font-semibold min-w-[50px] text-right ${
                          advanced.kelly_pct <= 2 ? 'text-green-400' : 
                          advanced.kelly_pct <= 5 ? 'text-yellow-400' : 'text-red-400'
                        }`}>
                          {formatPercent(advanced.kelly_pct)}
                        </span>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

export default StatsCard

