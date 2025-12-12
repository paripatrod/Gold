
import MetaTrader5 as mt5
from datetime import datetime, timedelta

def debug_multiple_tickets(tickets):
    if not mt5.initialize():
        print("MT5 Init Failed")
        return

    print(f"Calculating P/L for {len(tickets)} tickets...")
    
    total_profit = 0.0
    wins = 0
    losses = 0
    
    from_date = datetime.now() - timedelta(days=1)
    to_date = datetime.now() + timedelta(hours=1)

    for ticket in tickets:
        deals = mt5.history_deals_get(from_date, to_date, position=ticket)
        if deals:
            trade_profit = 0.0
            has_balance_op = False
            for d in deals:
                if d.type == mt5.DEAL_TYPE_BALANCE:
                    print(f"Ticket {ticket} has BALANCE operation: {d.profit}")
                    has_balance_op = True
                    continue # Skip balance
                
                trade_profit += d.profit + d.swap + d.commission
            
            # If no actual trade deals (only entry?), profit might be 0
            # Check if closed
            is_closed = False
            for d in deals:
                if d.entry == mt5.DEAL_ENTRY_OUT:
                    is_closed = True
            
            if is_closed:
                print(f"Ticket {ticket}: Profit = {trade_profit:.2f}")
                total_profit += trade_profit
                if trade_profit >= 0:
                    wins += 1
                else:
                    losses += 1
            else:
                print(f"Ticket {ticket}: Still Open")
        else:
            print(f"Ticket {ticket}: No deals found (Open?)")

    print(f"\n=== SUMMARY ===")
    print(f"Total Closed Profit: {total_profit:.2f}")
    print(f"Wins: {wins}")
    print(f"Losses: {losses}")
    
    mt5.shutdown()

if __name__ == "__main__":
    tickets = [419390552, 419392799, 419393979, 419395053, 419396061, 
               419399607, 419399621, 419400069, 419400092]
    debug_multiple_tickets(tickets)
