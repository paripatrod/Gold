"""
Quick backtest/KPI snapshot utility.

Reads `trade_history.json` and writes a concise KPI summary to
`test_output.txt` so we can compare runs without opening spreadsheets.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from datetime import datetime


def summarize(history_path: Path, output_path: Path) -> dict:
    if not history_path.exists():
        raise FileNotFoundError(f"{history_path} not found")

    trades = json.loads(history_path.read_text())
    profits = [t.get("profit", 0.0) for t in trades if isinstance(t, dict)]

    wins = sum(1 for p in profits if p > 0)
    losses = sum(1 for p in profits if p < 0)
    trades_count = len(profits)

    pnl = sum(profits)
    profit_factor = (
        sum(p for p in profits if p > 0) / max(1e-9, abs(sum(p for p in profits if p < 0)))
        if trades_count
        else 0
    )
    avg_win = statistics.mean([p for p in profits if p > 0]) if wins else 0
    avg_loss = statistics.mean([p for p in profits if p < 0]) if losses else 0

    summary = {
        "timestamp": datetime.now().isoformat(),
        "trades": trades_count,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round((wins / trades_count * 100) if trades_count else 0, 2),
        "pnl": round(pnl, 2),
        "profit_factor": round(profit_factor, 3),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
    }

    lines = [
        f"Backtest snapshot @ {summary['timestamp']}",
        f"Trades: {trades_count} | WinRate: {summary['win_rate_pct']}% | PF: {summary['profit_factor']}",
        f"PnL: {summary['pnl']} | AvgWin: {summary['avg_win']} | AvgLoss: {summary['avg_loss']}",
    ]
    output_path.write_text("\n".join(lines))
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    try:
        result = summarize(root / "trade_history.json", root / "test_output.txt")
        print(result)
    except Exception as exc:
        print(f"snapshot failed: {exc}")

