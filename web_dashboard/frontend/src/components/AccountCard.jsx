import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts'
import { generateBalanceTrendData, formatCurrency, formatPercent, getPLColor } from '../utils/chartUtils'

function AccountCard({ data }) {
  if (!data?.account) {
    return (
      <div className="bg-dark-card rounded-lg p-6 border border-dark-border animate-fade-in">
        <h2 className="text-xl font-semibold text-white mb-4">💰 Account</h2>
        <p className="text-gray-400">No data available</p>
      </div>
    )
  }

  const account = data.account
  const profit = account.profit || 0
  const drawdown = account.drawdown || 0
  const balance = account.balance || 0
  const equity = account.equity || balance

  // Generate balance trend data
  const tradeHistory = data?.stats?.recent_trades || []
  const balanceData = generateBalanceTrendData(tradeHistory, balance)

  return (
    <div className="bg-dark-card rounded-lg p-6 border border-dark-border animate-fade-in hover:border-blue-500/50 transition-all">
      <h2 className="text-xl font-semibold text-white mb-4 flex items-center gap-2">
        💰 Account
        {profit !== 0 && (
          <span className={`text-xs px-2 py-1 rounded-full ${
            profit > 0 ? 'bg-green-500/20 text-green-400' : 'bg-red-500/20 text-red-400'
          } ${profit > 0 ? 'pulse-glow-profit' : 'pulse-glow-loss'}`}>
            {profit > 0 ? '↑' : '↓'}
          </span>
        )}
      </h2>
      
      {/* Balance Trend Chart */}
      {balanceData.length > 1 && (
        <div className="mb-4 h-24">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={balanceData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
              <XAxis 
                dataKey="time" 
                stroke="#94a3b8"
                fontSize={10}
                tick={{ fill: '#94a3b8' }}
              />
              <YAxis 
                stroke="#94a3b8"
                fontSize={10}
                tick={{ fill: '#94a3b8' }}
                domain={['auto', 'auto']}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#1e293b',
                  border: '1px solid #334155',
                  borderRadius: '8px',
                  color: '#e2e8f0'
                }}
                formatter={(value) => formatCurrency(value)}
              />
              <Line 
                type="monotone" 
                dataKey="balance" 
                stroke={getPLColor(profit)}
                strokeWidth={2}
                dot={false}
                activeDot={{ r: 4, fill: getPLColor(profit) }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
      
      <div className="space-y-3">
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Balance</span>
          <span className="text-white font-semibold text-lg animate-number">
            {formatCurrency(balance)}
          </span>
        </div>
        
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Equity</span>
          <span className="text-white font-semibold text-lg animate-number">
            {formatCurrency(equity)}
          </span>
        </div>
        
        <div className="flex justify-between items-center p-3 bg-dark-bg rounded-lg border border-dark-border">
          <span className="text-gray-400">Floating P/L</span>
          <span className={`font-bold text-xl animate-number transition-colors ${
            profit >= 0 ? 'text-green-400' : 'text-red-400'
          }`}>
            {formatCurrency(profit)}
          </span>
        </div>
        
        <div className="flex justify-between items-center">
          <span className="text-gray-400">Drawdown</span>
          <div className="flex items-center gap-2">
            <div className="w-24 h-2 bg-dark-bg rounded-full overflow-hidden">
              <div 
                className={`h-full transition-all ${
                  drawdown > 5 ? 'bg-red-500' : drawdown > 2 ? 'bg-yellow-500' : 'bg-green-500'
                }`}
                style={{ width: `${Math.min(drawdown * 10, 100)}%` }}
              />
            </div>
            <span className={`font-semibold min-w-[60px] text-right ${
              drawdown > 5 ? 'text-red-400' : drawdown > 2 ? 'text-yellow-400' : 'text-green-400'
            }`}>
              {formatPercent(drawdown)}
            </span>
          </div>
        </div>
        
        <div className="pt-2 border-t border-dark-border space-y-2">
          <div className="flex justify-between items-center">
            <span className="text-gray-400">Margin Level</span>
            <span className="text-white font-semibold">
              {account.margin_level ? formatPercent(account.margin_level) : 'N/A'}
            </span>
          </div>
          {account.free_margin !== undefined && (
            <div className="flex justify-between items-center">
              <span className="text-gray-400">Free Margin</span>
              <span className="text-white font-semibold">
                {formatCurrency(account.free_margin)}
              </span>
            </div>
          )}
          {account.leverage && (
            <div className="flex justify-between items-center">
              <span className="text-gray-400">Leverage</span>
              <span className="text-blue-400 font-semibold">
                1:{account.leverage}
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default AccountCard

