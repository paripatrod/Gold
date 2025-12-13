function AICard({ data }) {
  if (!data?.ai) {
    return (
      <div className="bg-dark-card rounded-lg p-6 border border-dark-border">
        <h2 className="text-xl font-semibold text-white mb-4">🧠 AI Prediction</h2>
        <p className="text-gray-400">No data available</p>
      </div>
    )
  }

  const ai = data.ai
  const confidence = (ai.confidence || 0) * 100
  const direction = ai.direction || 'NEUTRAL'
  
  const getDirectionColor = (dir) => {
    if (dir === 'UP') return 'text-green-400'
    if (dir === 'DOWN') return 'text-red-400'
    return 'text-yellow-400'
  }

  const getConfidenceColor = (conf) => {
    if (conf >= 70) return 'bg-green-500'
    if (conf >= 50) return 'bg-yellow-500'
    return 'bg-red-500'
  }

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border">
      <h2 className="text-xl font-semibold text-white mb-4">🧠 AI Prediction</h2>
      
      <div className="space-y-4">
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Direction</span>
          <span className={`text-2xl font-bold ${getDirectionColor(direction)}`}>
            {direction}
          </span>
        </div>
        
        <div>
          <div className="flex justify-between items-center mb-2">
            <span className="text-gray-400">Confidence</span>
            <span className="text-white font-semibold">{confidence.toFixed(1)}%</span>
          </div>
          <div className="w-full bg-gray-700 rounded-full h-3">
            <div
              className={`h-3 rounded-full transition-all ${getConfidenceColor(confidence)}`}
              style={{ width: `${Math.min(confidence, 100)}%` }}
            ></div>
          </div>
        </div>
        
        <div className="pt-2 border-t border-dark-border space-y-2">
          <div className="flex justify-between items-center">
            <span className="text-gray-400">Status</span>
            <span className={ai.trained ? 'text-green-400' : 'text-yellow-400'}>
              {ai.trained ? '✓ Trained' : 'Training...'}
            </span>
          </div>
          
          {ai.model_count !== undefined && (
            <div className="flex justify-between items-center">
              <span className="text-gray-400">Active Models</span>
              <span className="text-white">{ai.model_count}</span>
            </div>
          )}
          
          {ai.regime && (
            <div className="flex justify-between items-center">
              <span className="text-gray-400">Regime</span>
              <span className="text-blue-400">{ai.regime.replace(/_/g, ' ')}</span>
            </div>
          )}
          
          {ai.models && Object.keys(ai.models).length > 0 && (
            <div className="pt-2 border-t border-dark-border">
              <p className="text-gray-400 text-sm mb-2">Model Scores:</p>
              <div className="space-y-1">
                {Object.entries(ai.models)
                  .sort((a, b) => b[1] - a[1])
                  .slice(0, 3)
                  .map(([name, score]) => (
                    <div key={name} className="flex justify-between text-sm">
                      <span className="text-gray-500">{name}</span>
                      <span className="text-white">{score.toFixed(1)}%</span>
                    </div>
                  ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default AICard

