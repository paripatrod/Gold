import { formatNumber } from '../utils/chartUtils'

function SignalsCard({ data }) {
  const signal = data?.signal

  if (!signal) {
    return (
      <div className="bg-dark-card rounded-lg p-6 border border-dark-border animate-fade-in">
        <h2 className="text-xl font-semibold text-white mb-4">🎯 Signal</h2>
        <div className="text-center py-8">
          <div className="text-4xl mb-2 animate-pulse">⏳</div>
          <p className="text-gray-400">Scanning for signals...</p>
        </div>
      </div>
    )
  }

  const quality = signal.quality || 0
  const maxQuality = 10 // Adjust based on your QUALITY_MAX_SCORE
  const qualityPercent = (quality / maxQuality) * 100
  const filledStars = Math.min(quality, maxQuality)
  const emptyStars = maxQuality - filledStars

  const getQualityColor = (q) => {
    if (q >= 8) return '#22c55e' // green
    if (q >= 5) return '#f59e0b' // yellow
    return '#ef4444' // red
  }

  const qualityColor = getQualityColor(quality)

  // Calculate risk/reward ratio
  const riskReward = signal.sl && signal.tp && signal.price
    ? Math.abs((signal.tp - signal.price) / (signal.price - signal.sl))
    : 0

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border animate-fade-in hover:border-blue-500/50 transition-all">
      <h2 className="text-xl font-semibold text-white mb-4 flex items-center gap-2">
        🎯 Signal
        <span className={`text-xs px-2 py-1 rounded-full ${
          signal.direction === 'BUY' 
            ? 'bg-green-500/20 text-green-400 border border-green-500/30' 
            : 'bg-red-500/20 text-red-400 border border-red-500/30'
        } animate-pulse-slow`}>
          ACTIVE
        </span>
      </h2>
      
      <div className="space-y-4">
        {/* Direction Display */}
        <div className="p-4 bg-dark-bg rounded-lg border border-dark-border text-center">
          <div className="text-xs text-gray-400 mb-2">Signal Direction</div>
          <div className={`text-4xl font-bold animate-scale-in ${
            signal.direction === 'BUY' ? 'text-green-400' : 'text-red-400'
          }`}>
            {signal.direction}
          </div>
        </div>
        
        {/* Quality Visualization */}
        <div className="p-4 bg-dark-bg rounded-lg border border-dark-border">
          <div className="flex justify-between items-center mb-3">
            <span className="text-gray-400">Signal Quality</span>
            <span className="text-white font-bold text-xl" style={{ color: qualityColor }}>
              {quality}/{maxQuality}
            </span>
          </div>
          
          {/* Quality Progress Bar */}
          <div className="w-full h-4 bg-dark-card rounded-full overflow-hidden mb-2">
            <div
              className="h-full transition-all"
              style={{ 
                width: `${qualityPercent}%`,
                backgroundColor: qualityColor
              }}
            />
          </div>
          
          {/* Star Rating */}
          <div className="flex gap-1 justify-center">
            {Array(filledStars).fill(0).map((_, i) => (
              <span key={i} className="text-yellow-400 text-lg animate-scale-in" style={{ animationDelay: `${i * 0.1}s` }}>
                ★
              </span>
            ))}
            {Array(emptyStars).fill(0).map((_, i) => (
              <span key={i} className="text-gray-600 text-lg">☆</span>
            ))}
          </div>
        </div>
        
        {/* Price Levels */}
        <div className="pt-2 border-t border-dark-border space-y-3">
          <div className="grid grid-cols-3 gap-2">
            <div className="p-2 bg-dark-bg rounded border border-dark-border text-center">
              <div className="text-xs text-gray-400 mb-1">Entry</div>
              <div className="text-white font-semibold">{formatNumber(signal.price, 2)}</div>
            </div>
            <div className="p-2 bg-dark-bg rounded border border-red-500/30 text-center">
              <div className="text-xs text-gray-400 mb-1">Stop Loss</div>
              <div className="text-red-400 font-semibold">{formatNumber(signal.sl, 2)}</div>
            </div>
            <div className="p-2 bg-dark-bg rounded border border-green-500/30 text-center">
              <div className="text-xs text-gray-400 mb-1">Take Profit</div>
              <div className="text-green-400 font-semibold">{formatNumber(signal.tp, 2)}</div>
            </div>
          </div>

          {/* Risk/Reward Ratio */}
          {riskReward > 0 && (
            <div className="p-3 bg-dark-bg rounded border border-dark-border">
              <div className="flex justify-between items-center">
                <span className="text-gray-400">Risk/Reward</span>
                <span className={`font-bold ${
                  riskReward >= 2 ? 'text-green-400' : riskReward >= 1 ? 'text-yellow-400' : 'text-red-400'
                }`}>
                  1:{riskReward.toFixed(2)}
                </span>
              </div>
              <div className="w-full h-2 bg-dark-card rounded-full overflow-hidden mt-2">
                <div
                  className={`h-full ${
                    riskReward >= 2 ? 'bg-green-500' : riskReward >= 1 ? 'bg-yellow-500' : 'bg-red-500'
                  }`}
                  style={{ width: `${Math.min((riskReward / 3) * 100, 100)}%` }}
                />
              </div>
            </div>
          )}
          
          {/* Entry Type Info */}
          {signal.entry_type_description && (
            <div className="pt-2 border-t border-dark-border space-y-2">
              <div className="flex justify-between items-center">
                <span className="text-gray-400">Entry Type</span>
                <span className="text-blue-400 text-sm font-semibold px-2 py-1 bg-blue-500/20 rounded">
                  {signal.entry_type_description}
                </span>
              </div>
              
              {signal.entry_type_priority !== undefined && (
                <div className="flex justify-between items-center">
                  <span className="text-gray-400">Priority</span>
                  <div className="flex items-center gap-2">
                    <div className="w-24 h-2 bg-dark-bg rounded-full overflow-hidden">
                      <div
                        className={`h-full ${
                          signal.entry_type_priority <= 2 ? 'bg-green-500' :
                          signal.entry_type_priority <= 3 ? 'bg-yellow-500' : 'bg-red-500'
                        }`}
                        style={{ width: `${(signal.entry_type_priority / 5) * 100}%` }}
                      />
                    </div>
                    <span className={`text-sm font-semibold min-w-[40px] text-right ${
                      signal.entry_type_priority <= 2 ? 'text-green-400' :
                      signal.entry_type_priority <= 3 ? 'text-yellow-400' : 'text-white'
                    }`}>
                      {signal.entry_type_priority}/5
                    </span>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default SignalsCard

