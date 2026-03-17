import yfinance as yf
import numpy as np
from rich.console import Console
from rich.table import Table
from rich import box
from datetime import datetime

console = Console()

def calculate_iv_rank(ticker_symbol: str):
    ticker = yf.Ticker(ticker_symbol)

    # Get historical price data for HV calculation
    hist = ticker.history(period="1y")
    if hist.empty:
        console.print("[red]No historical data found.[/red]")
        return

    # --- Historical Volatility (rolling 30d annualized) ---
    hist["returns"] = hist["Close"].pct_change()
    hist["HV_30"] = hist["returns"].rolling(30).std() * (252 ** 0.5) * 100

    # --- Collect IV from options across all expirations ---
    expirations = ticker.options
    if not expirations:
        console.print("[red]No options data available for this ticker.[/red]")
        return

    iv_samples = []

    console.print(f"\n[dim]Fetching options data across {len(expirations)} expirations...[/dim]")

    for exp in expirations[:8]:  # limit to next 8 expirations for speed
        try:
            chain = ticker.option_chain(exp)
            calls = chain.calls[chain.calls["impliedVolatility"] > 0]
            puts = chain.puts[chain.puts["impliedVolatility"] > 0]

            # Use ATM options (closest strike to current price)
            current_price = hist["Close"].iloc[-1]

            for df in [calls, puts]:
                df = df.copy()
                df["distance"] = abs(df["strike"] - current_price)
                atm = df.nsmallest(3, "distance")
                iv_samples.extend(atm["impliedVolatility"].tolist())
        except Exception:
            continue

    if not iv_samples:
        console.print("[red]Could not retrieve IV data.[/red]")
        return

    # --- IV Rank & Percentile ---
    current_iv = np.median(iv_samples) * 100
    iv_low = np.percentile(iv_samples, 5) * 100
    iv_high = np.percentile(iv_samples, 95) * 100
    iv_rank = ((current_iv - iv_low) / (iv_high - iv_low)) * 100 if iv_high != iv_low else 0
    iv_percentile = (np.sum(np.array(iv_samples) * 100 < current_iv) / len(iv_samples)) * 100

    # --- HV Stats ---
    current_hv = hist["HV_30"].iloc[-1]
    hv_52w_low = hist["HV_30"].min()
    hv_52w_high = hist["HV_30"].max()
    iv_hv_spread = current_iv - current_hv

    # --- IV Rating ---
    if iv_rank >= 50:
        rating = "[bold green]HIGH — Favorable for selling options[/bold green]"
    elif iv_rank >= 30:
        rating = "[bold yellow]NEUTRAL — Moderate premium[/bold yellow]"
    else:
        rating = "[bold red]LOW — Unfavorable for selling options[/bold red]"

    # --- Visual IV Rank Bar ---
    bar_length = 30
    filled = int((iv_rank / 100) * bar_length)
    bar = "█" * filled + "░" * (bar_length - filled)
    if iv_rank >= 50:
        bar_colored = f"[green]{bar}[/green]"
    elif iv_rank >= 30:
        bar_colored = f"[yellow]{bar}[/yellow]"
    else:
        bar_colored = f"[red]{bar}[/red]"

    # --- Table 1: IV Rank ---
    t1 = Table(
        title=f"{ticker_symbol.upper()} — IV Rank Calculator",
        box=box.ROUNDED,
        header_style="bold cyan"
    )
    t1.add_column("Metric", style="bold")
    t1.add_column("Value", justify="right")

    t1.add_row("Current IV (ATM Median)", f"{current_iv:.2f}%")
    t1.add_row("IV 52W Low", f"{iv_low:.2f}%")
    t1.add_row("IV 52W High", f"{iv_high:.2f}%")
    t1.add_row("IV Rank", f"{iv_rank:.1f} / 100")
    t1.add_row("IV Percentile", f"{iv_percentile:.1f}%")
    t1.add_row("IV Rank Bar", bar_colored)
    t1.add_row("Rating", rating)

    # --- Table 2: IV vs HV ---
    t2 = Table(
        title=f"{ticker_symbol.upper()} — IV vs Historical Volatility",
        box=box.ROUNDED,
        header_style="bold magenta"
    )
    t2.add_column("Metric", style="bold")
    t2.add_column("Value", justify="right")

    spread_color = "green" if iv_hv_spread > 0 else "red"
    t2.add_row("Current HV (30d)", f"{current_hv:.2f}%")
    t2.add_row("HV 52W Low", f"{hv_52w_low:.2f}%")
    t2.add_row("HV 52W High", f"{hv_52w_high:.2f}%")
    t2.add_row("IV - HV Spread", f"[{spread_color}]{iv_hv_spread:+.2f}%[/{spread_color}]")
    t2.add_row(
        "Premium Assessment",
        "[green]IV > HV — Options are expensive[/green]" if iv_hv_spread > 0
        else "[red]IV < HV — Options are cheap[/red]"
    )

    console.print()
    console.print(t1)
    console.print()
    console.print(t2)
    console.print()

# Run it
calculate_iv_rank("AAPL")