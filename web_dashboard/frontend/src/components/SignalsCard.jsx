function SignalsCard({ data }) {
  const signal = data?.signal

  if (!signal) {
    return (
      <div className="bg-dark-card rounded-lg p-6 border border-dark-border">
        <h2 className="text-xl font-semibold text-white mb-4">🎯 Signal</h2>
        <p className="text-gray-400">⏳ Scanning for signals...</p>
      </div>
    )
  }

  const quality = signal.quality || 0
  const maxQuality = 10 // Adjust based on your QUALITY_MAX_SCORE
  const filledStars = Math.min(quality, maxQuality)
  const emptyStars = maxQuality - filledStars

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border">
      <h2 className="text-xl font-semibold text-white mb-4">🎯 Signal</h2>
      
      <div className="space-y-4">
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Direction</span>
          <span className={`text-2xl font-bold ${
            signal.direction === 'BUY' ? 'text-green-400' : 'text-red-400'
          }`}>
            {signal.direction}
          </span>
        </div>
        
        <div>
          <div className="flex justify-between items-center mb-2">
            <span className="text-gray-400">Quality</span>
            <span className="text-white font-semibold">{quality}/{maxQuality}</span>
          </div>
          <div className="flex gap-1">
            {Array(filledStars).fill(0).map((_, i) => (
              <span key={i} className="text-yellow-400">★</span>
            ))}
            {Array(emptyStars).fill(0).map((_, i) => (
              <span key={i} className="text-gray-600">☆</span>
            ))}
          </div>
        </div>
        
        <div className="pt-2 border-t border-dark-border space-y-2">
          <div className="flex justify-between">
            <span className="text-gray-400">Entry</span>
            <span className="text-white">{signal.price?.toFixed(2)}</span>
          </div>
          
          <div className="flex justify-between">
            <span className="text-gray-400">Stop Loss</span>
            <span className="text-red-400">{signal.sl?.toFixed(2)}</span>
          </div>
          
          <div className="flex justify-between">
            <span className="text-gray-400">Take Profit</span>
            <span className="text-green-400">{signal.tp?.toFixed(2)}</span>
          </div>
          
          {signal.entry_type_description && (
            <div className="pt-2 border-t border-dark-border">
              <div className="flex justify-between">
                <span className="text-gray-400">Entry Type</span>
                <span className="text-blue-400 text-sm">{signal.entry_type_description}</span>
              </div>
              
              {signal.entry_type_priority !== undefined && (
                <div className="flex justify-between mt-1">
                  <span className="text-gray-400">Priority</span>
                  <span className={`text-sm ${
                    signal.entry_type_priority <= 2 ? 'text-green-400' :
                    signal.entry_type_priority <= 3 ? 'text-yellow-400' : 'text-white'
                  }`}>
                    {signal.entry_type_priority}/5
                  </span>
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

