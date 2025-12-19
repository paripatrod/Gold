/**
 * Utility functions for chart data transformation and formatting
 */

/**
 * Format number with commas and decimals
 */
export const formatNumber = (value, decimals = 2) => {
  if (value === null || value === undefined) return '0.00'
  return Number(value).toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals
  })
}

/**
 * Format currency
 */
export const formatCurrency = (value, currency = '$') => {
  if (value === null || value === undefined) return `${currency}0.00`
  const sign = value >= 0 ? '+' : ''
  return `${sign}${currency}${formatNumber(value)}`
}

/**
 * Format percentage
 */
export const formatPercent = (value, decimals = 1) => {
  if (value === null || value === undefined) return '0.0%'
  return `${Number(value).toFixed(decimals)}%`
}

/**
 * Generate price chart data from trade history
 */
export const generatePriceChartData = (tradeHistory = [], currentPrice = 0) => {
  if (!tradeHistory || tradeHistory.length === 0) {
    // Generate sample data if no history
    const data = []
    const now = Date.now()
    for (let i = 29; i >= 0; i--) {
      data.push({
        time: new Date(now - i * 60000).toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' }),
        price: currentPrice || 2000 + Math.random() * 100
      })
    }
    return data
  }

  // Use last 30 trades for price chart
  const recentTrades = tradeHistory.slice(-30)
  return recentTrades.map((trade, index) => ({
    time: trade.timestamp ? new Date(trade.timestamp).toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' }) : `T${index}`,
    price: trade.price || trade.price_open || currentPrice
  }))
}

/**
 * Generate P/L trend data from trade history
 */
export const generatePLTrendData = (tradeHistory = []) => {
  if (!tradeHistory || tradeHistory.length === 0) {
    return []
  }

  let cumulativePL = 0
  return tradeHistory.slice(-20).map((trade, index) => {
    const profit = trade.profit || 0
    cumulativePL += profit
    return {
      time: trade.timestamp ? new Date(trade.timestamp).toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' }) : `T${index}`,
      pl: cumulativePL,
      profit: profit
    }
  })
}

/**
 * Generate win rate data over time
 */
export const generateWinRateData = (dailyStats = {}) => {
  if (!dailyStats || Object.keys(dailyStats).length === 0) {
    return []
  }

  const sortedDays = Object.keys(dailyStats).sort()
  let cumulativeWins = 0
  let cumulativeLosses = 0

  return sortedDays.slice(-14).map(day => {
    const stats = dailyStats[day]
    cumulativeWins += stats.wins || 0
    cumulativeLosses += stats.losses || 0
    const total = cumulativeWins + cumulativeLosses
    const winRate = total > 0 ? (cumulativeWins / total) * 100 : 0

    return {
      date: new Date(day).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }),
      winRate: winRate,
      wins: cumulativeWins,
      losses: cumulativeLosses
    }
  })
}

/**
 * Generate balance trend data
 */
export const generateBalanceTrendData = (tradeHistory = [], currentBalance = 0) => {
  if (!tradeHistory || tradeHistory.length === 0) {
    return [{ time: 'Now', balance: currentBalance }]
  }

  let balance = currentBalance
  const data = [{ time: 'Now', balance: balance }]

  // Work backwards from current balance
  for (let i = tradeHistory.length - 1; i >= Math.max(0, tradeHistory.length - 20); i--) {
    const trade = tradeHistory[i]
    balance -= (trade.profit || 0)
    data.unshift({
      time: trade.timestamp ? new Date(trade.timestamp).toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' }) : `T${i}`,
      balance: balance
    })
  }

  return data
}

/**
 * Get color based on value (profit/loss)
 */
export const getPLColor = (value) => {
  if (value > 0) return '#22c55e' // green
  if (value < 0) return '#ef4444' // red
  return '#94a3b8' // gray
}

/**
 * Get color based on percentage
 */
export const getPercentColor = (value, thresholds = { good: 60, ok: 50 }) => {
  if (value >= thresholds.good) return '#22c55e' // green
  if (value >= thresholds.ok) return '#f59e0b' // yellow
  return '#ef4444' // red
}

/**
 * Get RSI color
 */
export const getRSIColor = (rsi) => {
  if (rsi > 70) return '#ef4444' // overbought - red
  if (rsi < 30) return '#22c55e' // oversold - green
  return '#94a3b8' // neutral - gray
}

/**
 * Generate gauge chart data for confidence
 */
export const generateGaugeData = (confidence = 0) => {
  const conf = Math.min(Math.max(confidence * 100, 0), 100)
  return [
    { name: 'Confidence', value: conf, fill: getPercentColor(conf, { good: 70, ok: 50 }) }
  ]
}

/**
 * Generate model comparison data
 */
export const generateModelComparisonData = (models = {}) => {
  if (!models || Object.keys(models).length === 0) {
    return []
  }

  return Object.entries(models)
    .map(([name, score]) => ({
      name: name.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase()),
      score: score * 100,
      fill: getPercentColor(score * 100, { good: 70, ok: 50 })
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 5)
}

/**
 * Generate entry type performance data
 */
export const generateEntryTypeData = (entryTypeStats = []) => {
  if (!entryTypeStats || entryTypeStats.length === 0) {
    return []
  }

  return entryTypeStats.map(stat => ({
    name: stat.description || stat.type || 'Unknown',
    winRate: stat.win_rate || 0,
    avgProfit: stat.avg_profit || 0,
    trades: stat.trades || 0,
    fill: getPercentColor(stat.win_rate || 0, { good: 60, ok: 50 })
  }))
}

/**
 * Animate number counter
 */
export const animateValue = (element, start, end, duration, formatter = (v) => v) => {
  if (!element) return
  
  const startTime = performance.now()
  const range = end - start

  const animate = (currentTime) => {
    const elapsed = currentTime - startTime
    const progress = Math.min(elapsed / duration, 1)
    
    const current = start + (range * progress)
    element.textContent = formatter(current)

    if (progress < 1) {
      requestAnimationFrame(animate)
    }
  }

  requestAnimationFrame(animate)
}

