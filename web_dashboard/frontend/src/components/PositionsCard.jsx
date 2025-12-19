import { formatCurrency, formatNumber, getPLColor } from '../utils/chartUtils'

function PositionsCard({ data }) {
  const positions = data?.positions || []
  const maxTrades = 5 // You can get this from config if available
  const totalProfit = positions.reduce((sum, pos) => sum + (pos.profit || 0), 0)

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border animate-fade-in hover:border-blue-500/50 transition-all">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-xl font-semibold text-white">
          📂 Positions
        </h2>
        <div className="flex items-center gap-2">
          <span className={`text-sm font-semibold ${
            positions.length >= maxTrades ? 'text-red-400' : 'text-green-400'
          }`}>
            {positions.length}/{maxTrades}
          </span>
          {totalProfit !== 0 && (
            <span className={`text-xs px-2 py-1 rounded-full ${
              totalProfit >= 0 ? 'bg-green-500/20 text-green-400' : 'bg-red-500/20 text-red-400'
            }`}>
              {formatCurrency(totalProfit)}
            </span>
          )}
        </div>
      </div>
      
      {positions.length === 0 ? (
        <div className="text-center py-8">
          <div className="text-4xl mb-2">📭</div>
          <p className="text-gray-400">No open positions</p>
        </div>
      ) : (
        <div className="space-y-3 max-h-96 overflow-y-auto">
          {positions.map((pos, index) => {
            const profit = pos.profit || 0
            const priceDiff = pos.price_current && pos.price_open 
              ? (pos.type === 'BUY' ? pos.price_current - pos.price_open : pos.price_open - pos.price_current)
              : 0
            const priceDiffPercent = pos.price_open 
              ? (priceDiff / pos.price_open) * 100 
              : 0

            return (
              <div
                key={pos.ticket}
                className="p-4 bg-dark-bg rounded-lg border border-dark-border hover:border-blue-500/50 transition-all animate-slide-up"
                style={{ animationDelay: `${index * 0.1}s` }}
              >
                {/* Header */}
                <div className="flex justify-between items-center mb-3">
                  <div className="flex items-center gap-2">
                    <span className={`px-3 py-1 rounded-full text-sm font-bold ${
                      pos.type === 'BUY' 
                        ? 'bg-green-500/20 text-green-400 border border-green-500/30' 
                        : 'bg-red-500/20 text-red-400 border border-red-500/30'
                    }`}>
                      {pos.type}
                    </span>
                    <span className="text-gray-400 text-xs">#{pos.ticket}</span>
                  </div>
                  <div className={`text-lg font-bold ${
                    profit >= 0 ? 'text-green-400' : 'text-red-400'
                  }`}>
                    {formatCurrency(profit)}
                  </div>
                </div>
                
                {/* Price Information */}
                <div className="grid grid-cols-2 gap-3 mb-3">
                  <div className="p-2 bg-dark-card rounded border border-dark-border">
                    <div className="text-xs text-gray-400 mb-1">Open Price</div>
                    <div className="text-white font-semibold">{formatNumber(pos.price_open, 2)}</div>
                  </div>
                  <div className="p-2 bg-dark-card rounded border border-dark-border">
                    <div className="text-xs text-gray-400 mb-1">Current Price</div>
                    <div className={`font-semibold ${
                      priceDiff >= 0 ? 'text-green-400' : 'text-red-400'
                    }`}>
                      {formatNumber(pos.price_current, 2)}
                    </div>
                  </div>
                </div>

                {/* Price Movement Indicator */}
                {pos.price_open && pos.price_current && (
                  <div className="mb-3">
                    <div className="flex justify-between items-center mb-1">
                      <span className="text-xs text-gray-400">Price Movement</span>
                      <span className={`text-xs font-semibold ${
                        priceDiff >= 0 ? 'text-green-400' : 'text-red-400'
                      }`}>
                        {priceDiff >= 0 ? '↑' : '↓'} {Math.abs(priceDiffPercent).toFixed(2)}%
                      </span>
                    </div>
                    <div className="w-full h-2 bg-dark-card rounded-full overflow-hidden">
                      <div 
                        className={`h-full transition-all ${
                          priceDiff >= 0 ? 'bg-green-500' : 'bg-red-500'
                        }`}
                        style={{ 
                          width: `${Math.min(Math.abs(priceDiffPercent) * 10, 100)}%` 
                        }}
                      />
                    </div>
                  </div>
                )}
                
                {/* Details Grid */}
                <div className="grid grid-cols-2 gap-2 text-sm pt-2 border-t border-dark-border">
                  <div>
                    <span className="text-gray-400">Volume: </span>
                    <span className="text-white font-semibold">{pos.volume}</span>
                  </div>
                  {pos.sl && (
                    <div>
                      <span className="text-gray-400">SL: </span>
                      <span className="text-red-400 font-semibold">{formatNumber(pos.sl, 2)}</span>
                    </div>
                  )}
                  {pos.tp && (
                    <div>
                      <span className="text-gray-400">TP: </span>
                      <span className="text-green-400 font-semibold">{formatNumber(pos.tp, 2)}</span>
                    </div>
                  )}
                  {pos.swap !== undefined && (
                    <div>
                      <span className="text-gray-400">Swap: </span>
                      <span className={`font-semibold ${
                        pos.swap >= 0 ? 'text-green-400' : 'text-red-400'
                      }`}>
                        {formatCurrency(pos.swap)}
                      </span>
                    </div>
                  )}
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

export default PositionsCard

