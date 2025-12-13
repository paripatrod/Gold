function AccountCard({ data }) {
  if (!data?.account) {
    return (
      <div className="bg-dark-card rounded-lg p-6 border border-dark-border">
        <h2 className="text-xl font-semibold text-white mb-4">💰 Account</h2>
        <p className="text-gray-400">No data available</p>
      </div>
    )
  }

  const account = data.account
  const profit = account.profit || 0
  const drawdown = account.drawdown || 0

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border">
      <h2 className="text-xl font-semibold text-white mb-4">💰 Account</h2>
      
      <div className="space-y-3">
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Balance</span>
          <span className="text-white font-semibold">${account.balance?.toFixed(2) || '0.00'}</span>
        </div>
        
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Equity</span>
          <span className="text-white font-semibold">${account.equity?.toFixed(2) || '0.00'}</span>
        </div>
        
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Floating P/L</span>
          <span className={`font-semibold ${profit >= 0 ? 'text-green-400' : 'text-red-400'}`}>
            ${profit >= 0 ? '+' : ''}{profit.toFixed(2)}
          </span>
        </div>
        
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Drawdown</span>
          <span className={`font-semibold ${
            drawdown > 5 ? 'text-red-400' : drawdown > 2 ? 'text-yellow-400' : 'text-green-400'
          }`}>
            {drawdown.toFixed(2)}%
          </span>
        </div>
        
        <div className="flex justify-between items-center pt-2 border-t border-dark-border">
          <span className="text-gray-400">Margin Level</span>
          <span className="text-white font-semibold">
            {account.margin_level ? account.margin_level.toFixed(2) + '%' : 'N/A'}
          </span>
        </div>
      </div>
    </div>
  )
}

export default AccountCard

