function PositionsCard({ data }) {
  const positions = data?.positions || []
  const maxTrades = 5 // You can get this from config if available

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border">
      <h2 className="text-xl font-semibold text-white mb-4">
        📂 Positions ({positions.length}/{maxTrades})
      </h2>
      
      {positions.length === 0 ? (
        <p className="text-gray-400">No open positions</p>
      ) : (
        <div className="space-y-3">
          {positions.map((pos) => (
            <div
              key={pos.ticket}
              className="p-3 bg-dark-bg rounded border border-dark-border"
            >
              <div className="flex justify-between items-center mb-2">
                <span className={`font-semibold ${
                  pos.type === 'BUY' ? 'text-green-400' : 'text-red-400'
                }`}>
                  {pos.type}
                </span>
                <span className="text-gray-400 text-sm">#{pos.ticket}</span>
              </div>
              
              <div className="space-y-1 text-sm">
                <div className="flex justify-between">
                  <span className="text-gray-400">Volume</span>
                  <span className="text-white">{pos.volume}</span>
                </div>
                
                <div className="flex justify-between">
                  <span className="text-gray-400">Open</span>
                  <span className="text-white">{pos.price_open?.toFixed(2)}</span>
                </div>
                
                <div className="flex justify-between">
                  <span className="text-gray-400">Current</span>
                  <span className="text-white">{pos.price_current?.toFixed(2)}</span>
                </div>
                
                <div className="flex justify-between pt-1 border-t border-dark-border">
                  <span className="text-gray-400">Profit</span>
                  <span className={`font-semibold ${
                    pos.profit >= 0 ? 'text-green-400' : 'text-red-400'
                  }`}>
                    ${pos.profit >= 0 ? '+' : ''}{pos.profit?.toFixed(2)}
                  </span>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

export default PositionsCard

