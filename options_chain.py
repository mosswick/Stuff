import yfinance as yf
from rich.console import Console
from rich.table import Table
from rich import box

console = Console()

def display_options_chain(ticker_symbol: str):
    ticker = yf.Ticker(ticker_symbol)
    
    # Get available expiration dates
    expirations = ticker.options
    console.print(f"\n[bold cyan]Available Expirations for {ticker_symbol.upper()}:[/bold cyan]")
    for i, date in enumerate(expirations):
        console.print(f"  [{i}] {date}")

    # Let user pick expiration
    choice = int(input("\nSelect expiration index: "))
    expiration = expirations[choice]

    # Fetch chain
    chain = ticker.option_chain(expiration)
    
    for side, df in [("CALLS", chain.calls), ("PUTS", chain.puts)]:
        df = df[["strike", "lastPrice", "bid", "ask", "volume", "openInterest", "impliedVolatility", "inTheMoney"]].copy()
        df["impliedVolatility"] = (df["impliedVolatility"] * 100).round(2).astype(str) + "%"
        df["inTheMoney"] = df["inTheMoney"].map({True: "✓", False: ""})

        table = Table(
            title=f"{ticker_symbol.upper()} {side} — Exp: {expiration}",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold magenta",
        )

        columns = {
            "Strike": "right",
            "Last": "right",
            "Bid": "right",
            "Ask": "right",
            "Volume": "right",
            "Open Int": "right",
            "IV": "right",
            "ITM": "center",
        }

        for col, justify in columns.items():
            table.add_column(col, justify=justify)

        for _, row in df.iterrows():
            itm_style = "bold green" if row["inTheMoney"] == "✓" else ""
            table.add_row(
                str(row["strike"]),
                f"${row['lastPrice']:.2f}",
                f"${row['bid']:.2f}",
                f"${row['ask']:.2f}",
                str(int(row["volume"]) if row["volume"] == row["volume"] else 0),
                str(int(row["openInterest"]) if row["openInterest"] == row["openInterest"] else 0),
                row["impliedVolatility"],
                row["inTheMoney"],
                style=itm_style,
            )

        console.print(table)
        console.print()

# Run it
display_options_chain("AAPL")