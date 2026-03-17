import yfinance as yf
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich import box

console = Console()

def analyze_stock(ticker_symbol: str, period: str = "6mo"):
    ticker = yf.Ticker(ticker_symbol)
    df = ticker.history(period=period)

    if df.empty:
        console.print("[red]No data found. Check the ticker symbol.[/red]")
        return

    # --- Daily Move ---
    df["daily_move"] = ((df["Close"] - df["Open"]) / df["Open"]) * 100
    df["daily_range"] = ((df["High"] - df["Low"]) / df["Open"]) * 100

    # --- Volatility (20-day rolling std of daily returns) ---
    df["daily_return"] = df["Close"].pct_change()
    df["volatility_20d"] = df["daily_return"].rolling(20).std() * (252 ** 0.5) * 100

    # --- Volume Trend ---
    df["vol_ma20"] = df["Volume"].rolling(20).mean()
    df["vol_ma5"] = df["Volume"].rolling(5).mean()
    vol_trend = "📈 Increasing" if df["vol_ma5"].iloc[-1] > df["vol_ma20"].iloc[-1] else "📉 Decreasing"

    # --- Summary Stats ---
    latest_close = df["Close"].iloc[-1]
    avg_daily_move = df["daily_move"].mean()
    avg_daily_range = df["daily_range"].mean()
    max_up_day = df["daily_move"].max()
    max_down_day = df["daily_move"].min()
    current_iv = df["volatility_20d"].iloc[-1]
    avg_volume = df["Volume"].mean()
    latest_volume = df["Volume"].iloc[-1]

    # --- Table 1: Price Stats ---
    t1 = Table(title=f"{ticker_symbol.upper()} — Price Statistics ({period})", box=box.ROUNDED, header_style="bold cyan")
    t1.add_column("Metric", style="bold")
    t1.add_column("Value", justify="right")

    t1.add_row("Latest Close", f"${latest_close:.2f}")
    t1.add_row("Avg Daily Move (Open→Close)", f"{avg_daily_move:+.2f}%")
    t1.add_row("Avg Daily Range (High-Low)", f"{avg_daily_range:.2f}%")
    t1.add_row("Biggest Up Day", f"[green]{max_up_day:+.2f}%[/green]")
    t1.add_row("Biggest Down Day", f"[red]{max_down_day:+.2f}%[/red]")
    t1.add_row("Annualized Volatility (20d)", f"{current_iv:.2f}%")

    # --- Table 2: Volume Stats ---
    t2 = Table(title=f"{ticker_symbol.upper()} — Volume Trends ({period})", box=box.ROUNDED, header_style="bold magenta")
    t2.add_column("Metric", style="bold")
    t2.add_column("Value", justify="right")

    t2.add_row("Latest Volume", f"{latest_volume:,.0f}")
    t2.add_row("Avg Volume (6mo)", f"{avg_volume:,.0f}")
    t2.add_row("5-Day Avg Volume", f"{df['vol_ma5'].iloc[-1]:,.0f}")
    t2.add_row("20-Day Avg Volume", f"{df['vol_ma20'].iloc[-1]:,.0f}")
    t2.add_row("Volume Trend", vol_trend)
    t2.add_row("vs Avg Volume", f"{((latest_volume / avg_volume) - 1) * 100:+.1f}%")

    console.print()
    console.print(t1)
    console.print()
    console.print(t2)
    console.print()

# Run it
analyze_stock("AAPL")