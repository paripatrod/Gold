function StatsCard({ data }) {
  const entryTypeStats = data?.entry_type_stats || []
  const martingale = data?.martingale_info
  const advanced = data?.advanced_info || {}

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border lg:col-span-3">
      <h2 className="text-xl font-semibold text-white mb-4">📊 Additional Statistics</h2>
      
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {/* Entry Type Stats */}
        {entryTypeStats.length > 0 && (
          <div>
            <h3 className="text-lg font-semibold text-white mb-3">Entry Type Performance</h3>
            <div className="space-y-2">
              {entryTypeStats.map((stat, idx) => (
                <div
                  key={idx}
                  className="p-3 bg-dark-bg rounded border border-dark-border"
                >
                  <div className="text-sm text-blue-400 mb-1">
                    {stat.description || stat.type}
                  </div>
                  <div className="flex justify-between text-sm">
                    <span className="text-gray-400">Win Rate</span>
                    <span className={`${
                      stat.win_rate >= 60 ? 'text-green-400' :
                      stat.win_rate >= 50 ? 'text-yellow-400' : 'text-red-400'
                    }`}>
                      {stat.win_rate.toFixed(1)}%
                    </span>
                  </div>
                  <div className="flex justify-between text-sm">
                    <span className="text-gray-400">Avg Profit</span>
                    <span className={stat.avg_profit >= 0 ? 'text-green-400' : 'text-red-400'}>
                      ${stat.avg_profit.toFixed(2)}
                    </span>
                  </div>
                  <div className="flex justify-between text-sm">
                    <span className="text-gray-400">Trades</span>
                    <span className="text-white">{stat.trades}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Martingale Info */}
        {martingale && (
          <div>
            <h3 className="text-lg font-semibold text-white mb-3">🎯 Martingale</h3>
            <div className="p-3 bg-dark-bg rounded border border-dark-border space-y-2">
              <div className="flex justify-between">
                <span className="text-gray-400">Mode</span>
                <span className={martingale.in_recovery ? 'text-red-400' : 'text-green-400'}>
                  {martingale.in_recovery ? `RECOVERY (L${martingale.current_level})` : 'NORMAL'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-gray-400">Next Lot</span>
                <span className="text-white">{martingale.next_lot}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-gray-400">Multiplier</span>
                <span className="text-white">{martingale.multiplier.toFixed(1)}x</span>
              </div>
              <div className="flex justify-between">
                <span className="text-gray-400">Consecutive Losses</span>
                <span className="text-red-400">{martingale.consecutive_losses}</span>
              </div>
            </div>
          </div>
        )}

        {/* Advanced Info */}
        {Object.keys(advanced).length > 0 && (
          <div>
            <h3 className="text-lg font-semibold text-white mb-3">🔬 Advanced Analysis</h3>
            <div className="p-3 bg-dark-bg rounded border border-dark-border space-y-2">
              {advanced.hurst !== undefined && (
                <div className="flex justify-between">
                  <span className="text-gray-400">Hurst Exponent</span>
                  <span className="text-white">{advanced.hurst.toFixed(2)}</span>
                </div>
              )}
              {advanced.buy_pressure !== undefined && (
                <div className="flex justify-between">
                  <span className="text-gray-400">Buy Pressure</span>
                  <span className="text-green-400">{(advanced.buy_pressure * 100).toFixed(0)}%</span>
                </div>
              )}
              {advanced.sell_pressure !== undefined && (
                <div className="flex justify-between">
                  <span className="text-gray-400">Sell Pressure</span>
                  <span className="text-red-400">{(advanced.sell_pressure * 100).toFixed(0)}%</span>
                </div>
              )}
              {advanced.kelly_pct !== undefined && (
                <div className="flex justify-between">
                  <span className="text-gray-400">Kelly Risk</span>
                  <span className="text-yellow-400">{advanced.kelly_pct.toFixed(1)}%</span>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

export default StatsCard

