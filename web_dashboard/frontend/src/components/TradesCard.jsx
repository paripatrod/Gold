function TradesCard({ data }) {
  if (!data?.stats) {
    return (
      <div className="bg-dark-card rounded-lg p-6 border border-dark-border">
        <h2 className="text-xl font-semibold text-white mb-4">📈 Trading Stats</h2>
        <p className="text-gray-400">No data available</p>
      </div>
    )
  }

  const stats = data.stats
  const winRate = stats.win_rate || 0
  const dailyPnl = stats.daily_pnl || 0

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border">
      <h2 className="text-xl font-semibold text-white mb-4">📈 Trading Stats</h2>
      
      <div className="space-y-3">
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Win Rate</span>
          <span className={`text-2xl font-bold ${
            winRate >= 60 ? 'text-green-400' : winRate >= 50 ? 'text-yellow-400' : 'text-red-400'
          }`}>
            {winRate.toFixed(1)}%
          </span>
        </div>
        
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Wins</span>
          <span className="text-green-400 font-semibold">{stats.wins || 0}</span>
        </div>
        
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Losses</span>
          <span className="text-red-400 font-semibold">{stats.losses || 0}</span>
        </div>
        
        <div className="pt-2 border-t border-dark-border">
          <div className="flex justify-between items-center">
            <span className="text-gray-400">Daily P/L</span>
            <span className={`text-xl font-semibold ${dailyPnl >= 0 ? 'text-green-400' : 'text-red-400'}`}>
              ${dailyPnl >= 0 ? '+' : ''}{dailyPnl.toFixed(2)}
            </span>
          </div>
        </div>
        
        {stats.check_count !== undefined && (
          <div className="pt-2 border-t border-dark-border">
            <div className="flex justify-between items-center">
              <span className="text-gray-400">Checks</span>
              <span className="text-gray-300">{stats.check_count.toLocaleString()}</span>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

export default TradesCard

