import { PieChart, Pie, Cell, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from 'recharts'
import { generateModelComparisonData, formatPercent, getPercentColor } from '../utils/chartUtils'

function AICard({ data }) {
  if (!data?.ai) {
    return (
      <div className="bg-dark-card rounded-lg p-6 border border-dark-border animate-fade-in">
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
    if (conf >= 70) return '#22c55e'
    if (conf >= 50) return '#f59e0b'
    return '#ef4444'
  }

  // Generate gauge data for confidence
  const gaugeData = [
    { name: 'Confidence', value: confidence, fill: getConfidenceColor(confidence) },
    { name: 'Remaining', value: 100 - confidence, fill: '#1e293b' }
  ]

  // Generate model comparison data
  const modelData = generateModelComparisonData(ai.models || {})

  // Gauge chart for confidence
  const renderConfidenceGauge = () => {
    const angle = (confidence / 100) * 180 - 90
    const radius = 60
    const cx = 80
    const cy = 80
    
    return (
      <div className="relative flex items-center justify-center">
        <svg width="160" height="100" viewBox="0 0 160 100">
          {/* Background arc */}
          <path
            d={`M 20 80 A ${radius} ${radius} 0 0 1 140 80`}
            fill="none"
            stroke="#1e293b"
            strokeWidth="12"
            strokeLinecap="round"
          />
          {/* Confidence arc */}
          <path
            d={`M 20 80 A ${radius} ${radius} 0 ${confidence > 50 ? 1 : 0} 1 ${140} 80`}
            fill="none"
            stroke={getConfidenceColor(confidence)}
            strokeWidth="12"
            strokeLinecap="round"
            strokeDasharray={`${(confidence / 100) * Math.PI * radius} ${Math.PI * radius}`}
            style={{ transition: 'all 0.5s ease' }}
          />
          {/* Needle */}
          <line
            x1={cx}
            y1={cy}
            x2={cx + radius * Math.cos((angle * Math.PI) / 180)}
            y2={cy + radius * Math.sin((angle * Math.PI) / 180)}
            stroke={getConfidenceColor(confidence)}
            strokeWidth="3"
            strokeLinecap="round"
            style={{ transition: 'all 0.5s ease' }}
          />
          {/* Center dot */}
          <circle cx={cx} cy={cy} r="4" fill={getConfidenceColor(confidence)} />
        </svg>
        <div className="absolute bottom-0 text-center">
          <div className="text-2xl font-bold" style={{ color: getConfidenceColor(confidence) }}>
            {confidence.toFixed(1)}%
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border animate-fade-in hover:border-blue-500/50 transition-all">
      <h2 className="text-xl font-semibold text-white mb-4 flex items-center gap-2">
        🧠 AI Prediction
        {ai.trained && (
          <span className="text-xs px-2 py-1 bg-green-500/20 text-green-400 rounded-full">
            ✓ Active
          </span>
        )}
      </h2>
      
      <div className="space-y-4">
        {/* Direction Display */}
        <div className="p-4 bg-dark-bg rounded-lg border border-dark-border text-center">
          <div className="text-xs text-gray-400 mb-2">Predicted Direction</div>
          <div className={`text-3xl font-bold ${getDirectionColor(direction)} animate-scale-in`}>
            {direction}
          </div>
        </div>
        
        {/* Confidence Gauge */}
        <div className="p-4 bg-dark-bg rounded-lg border border-dark-border">
          <div className="text-xs text-gray-400 mb-3 text-center">Confidence Level</div>
          {renderConfidenceGauge()}
        </div>
        
        {/* Model Performance Chart */}
        {modelData.length > 0 && (
          <div className="pt-2 border-t border-dark-border">
            <div className="text-sm text-gray-400 mb-3">Model Performance</div>
            <div className="h-32">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={modelData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                  <XAxis 
                    dataKey="name" 
                    stroke="#94a3b8"
                    fontSize={10}
                    tick={{ fill: '#94a3b8' }}
                    angle={-45}
                    textAnchor="end"
                    height={60}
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
                  <Bar dataKey="score" radius={[4, 4, 0, 0]}>
                    {modelData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
        
        {/* Status Info */}
        <div className="pt-2 border-t border-dark-border space-y-2">
          <div className="flex justify-between items-center">
            <span className="text-gray-400">Status</span>
            <span className={`px-2 py-1 rounded text-sm font-semibold ${
              ai.trained ? 'bg-green-500/20 text-green-400' : 'bg-yellow-500/20 text-yellow-400'
            }`}>
              {ai.trained ? '✓ Trained' : 'Training...'}
            </span>
          </div>
          
          {ai.model_count !== undefined && (
            <div className="flex justify-between items-center">
              <span className="text-gray-400">Active Models</span>
              <span className="text-white font-semibold">{ai.model_count}</span>
            </div>
          )}
          
          {ai.regime && (
            <div className="flex justify-between items-center">
              <span className="text-gray-400">Regime</span>
              <span className="text-blue-400 text-sm font-semibold">
                {ai.regime.replace(/_/g, ' ')}
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default AICard

