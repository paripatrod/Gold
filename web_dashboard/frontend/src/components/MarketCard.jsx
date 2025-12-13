function MarketCard({ data }) {
  if (!data?.market) {
    return (
      <div className="bg-dark-card rounded-lg p-6 border border-dark-border">
        <h2 className="text-xl font-semibold text-white mb-4">📊 Market</h2>
        <p className="text-gray-400">No data available</p>
      </div>
    )
  }

  const market = data.market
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

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border">
      <h2 className="text-xl font-semibold text-white mb-4">📊 Market</h2>
      
      <div className="space-y-3">
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Symbol</span>
          <span className="text-white font-semibold">{market.symbol || 'N/A'}</span>
        </div>
        
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Bid</span>
          <span className="text-white font-semibold">{market.bid?.toFixed(2) || '0.00'}</span>
        </div>
        
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Ask</span>
          <span className="text-white font-semibold">{market.ask?.toFixed(2) || '0.00'}</span>
        </div>
        
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Spread</span>
          <span className="text-gray-300">{market.spread?.toFixed(2) || '0.00'}</span>
        </div>
        
        <div className="pt-2 border-t border-dark-border space-y-2">
          <div className="flex justify-between items-center">
            <span className="text-gray-400">RSI</span>
            <span className={`font-semibold ${
              market.rsi > 70 ? 'text-red-400' : market.rsi < 30 ? 'text-green-400' : 'text-white'
            }`}>
              {market.rsi?.toFixed(1) || '0.0'}
            </span>
          </div>
          
          <div className="flex justify-between items-center">
            <span className="text-gray-400">ATR</span>
            <span className="text-white">{market.atr?.toFixed(2) || '0.00'}</span>
          </div>
          
          <div className="flex justify-between items-center">
            <span className="text-gray-400">ADX</span>
            <span className="text-white">{market.adx?.toFixed(1) || '0.0'}</span>
          </div>
          
          <div className="flex justify-between items-center">
            <span className="text-gray-400">Zone</span>
            <span className={getZoneColor(market.pd_zone)}>
              {market.pd_zone || 'N/A'}
            </span>
          </div>
          
          <div className="flex justify-between items-center">
            <span className="text-gray-400">Structure</span>
            <span className="text-white">{market.structure || 'N/A'}</span>
          </div>
          
          {market.trend_status && (
            <div className="flex justify-between items-center pt-2 border-t border-dark-border">
              <span className="text-gray-400">Trend</span>
              <span className={getTrendStatusColor(market.trend_status)}>
                {market.trend_status.replace(/_/g, ' ')}
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default MarketCard

