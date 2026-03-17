"""
RVOL Scanner — Relative Volume Scanner
=======================================
Scans a watchlist of tickers and ranks them by relative volume (RVOL).
RVOL = Current Volume / Average Volume over N days

Requirements:
    pip install yfinance pandas tabulate

Usage:
    python rvol_scanner.py
    python rvol_scanner.py --tickers AAPL MSFT TSLA --period 20 --threshold 1.5
"""

import argparse
import sys
from datetime import datetime, timedelta

try:
    import yfinance as yf
except ImportError:
    sys.exit("Missing dependency: pip install yfinance")

try:
    import pandas as pd
except ImportError:
    sys.exit("Missing dependency: pip install pandas")

try:
    from tabulate import tabulate
except ImportError:
    tabulate = None  # fallback to manual formatting


# ── Default watchlist ────────────────────────────────────────────────
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "NVDA", "AMD",
    "NFLX", "BA", "DIS", "JPM", "GS", "V", "MA", "PYPL", "SQ",
    "COIN", "SOFI", "PLTR", "RIVN", "NIO", "SNAP", "UBER", "ABNB",
    "SPY", "QQQ", "IWM", "XLF", "XLE", "SMCI", "ARM", "MARA",
    "RIOT", "GME", "AMC", "HOOD", "RBLX", "CRWD", "PANW",
]


def fetch_rvol_data(
    tickers: list[str],
    lookback_days: int = 20,
    intraday: bool = False,
) -> pd.DataFrame:
    """
    For each ticker, compute:
      - today_vol        : volume so far today (or last trading day)
      - avg_vol          : average daily volume over `lookback_days`
      - rvol             : today_vol / avg_vol
      - price            : last close
      - change_pct       : % change from previous close
      - avg_daily_dollar : avg_vol * price  (liquidity proxy)
    """
    # Pull enough history to cover lookback + today
    download_days = lookback_days + 10  # buffer for weekends/holidays
    start = (datetime.now() - timedelta(days=download_days)).strftime("%Y-%m-%d")

    print(f"\nFetching data for {len(tickers)} tickers …")
    data = yf.download(
        tickers,
        start=start,
        group_by="ticker",
        progress=False,
        threads=True,
    )

    results = []
    for ticker in tickers:
        try:
            if len(tickers) == 1:
                df = data.copy()
            else:
                df = data[ticker].dropna()

            if df.empty or len(df) < lookback_days + 1:
                continue

            # Latest bar
            today_vol = float(df["Volume"].iloc[-1])
            price = float(df["Close"].iloc[-1])
            prev_close = float(df["Close"].iloc[-2])
            change_pct = ((price - prev_close) / prev_close) * 100

            # Average volume (excluding today)
            hist_vol = df["Volume"].iloc[-(lookback_days + 1):-1]
            avg_vol = float(hist_vol.mean())

            if avg_vol == 0:
                continue

            rvol = today_vol / avg_vol
            avg_daily_dollar = avg_vol * price

            results.append({
                "Ticker": ticker,
                "Price": round(price, 2),
                "Chg%": round(change_pct, 2),
                "Today Vol": int(today_vol),
                "Avg Vol": int(avg_vol),
                "RVOL": round(rvol, 2),
                "Avg $ Vol": round(avg_daily_dollar / 1e6, 1),  # in millions
            })

        except Exception:
            continue

    df_results = pd.DataFrame(results)
    if not df_results.empty:
        df_results.sort_values("RVOL", ascending=False, inplace=True)
        df_results.reset_index(drop=True, inplace=True)
        df_results.index += 1  # 1-based ranking

    return df_results


def format_volume(val: int) -> str:
    """Human-readable volume: 1.2M, 350.5K, etc."""
    if val >= 1_000_000:
        return f"{val / 1e6:.1f}M"
    elif val >= 1_000:
        return f"{val / 1e3:.1f}K"
    return str(val)


def display_results(df: pd.DataFrame, threshold: float):
    """Pretty-print the scanner results."""
    if df.empty:
        print("\nNo results found. Market may be closed or tickers invalid.")
        return

    # Filter by threshold
    filtered = df[df["RVOL"] >= threshold].copy()

    # Format columns for display
    display = filtered.copy()
    display["Today Vol"] = display["Today Vol"].apply(format_volume)
    display["Avg Vol"] = display["Avg Vol"].apply(format_volume)
    display["Avg $ Vol"] = display["Avg $ Vol"].apply(lambda x: f"${x}M")
    display["Chg%"] = display["Chg%"].apply(lambda x: f"+{x}%" if x > 0 else f"{x}%")
    display["RVOL"] = display["RVOL"].apply(lambda x: f"{x:.2f}x")

    total = len(df)
    hits = len(filtered)

    print(f"\n{'='*70}")
    print(f"  RVOL SCANNER — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  Threshold: {threshold}x | Hits: {hits}/{total} tickers")
    print(f"{'='*70}\n")

    if filtered.empty:
        print(f"  No tickers above {threshold}x RVOL threshold.\n")
        print("  Highest RVOL in scan:")
        top3 = df.head(3)
        for _, row in top3.iterrows():
            print(f"    {row['Ticker']:6s}  {row['RVOL']:.2f}x")
        return

    if tabulate:
        print(tabulate(display, headers="keys", tablefmt="simple", showindex=True))
    else:
        # Fallback formatting
        header = f"{'#':>3}  {'Ticker':>6}  {'Price':>8}  {'Chg%':>8}  {'TodayVol':>10}  {'AvgVol':>10}  {'RVOL':>7}  {'Avg$Vol':>9}"
        print(header)
        print("-" * len(header))
        for idx, row in display.iterrows():
            print(
                f"{idx:>3}  {row['Ticker']:>6}  {row['Price']:>8}  "
                f"{row['Chg%']:>8}  {row['Today Vol']:>10}  {row['Avg Vol']:>10}  "
                f"{row['RVOL']:>7}  {row['Avg $ Vol']:>9}"
            )

    print(f"\n  Legend: RVOL = Today Volume / {df.attrs.get('lookback', 20)}-Day Avg Volume")
    print(f"  Avg $ Vol = Average Daily Dollar Volume (millions)\n")


def main():
    parser = argparse.ArgumentParser(description="RVOL Scanner — Find unusual volume")
    parser.add_argument(
        "--tickers", "-t",
        nargs="+",
        default=None,
        help="Space-separated list of tickers (default: built-in watchlist)",
    )
    parser.add_argument(
        "--file", "-f",
        type=str,
        default=None,
        help="Path to a text file with one ticker per line",
    )
    parser.add_argument(
        "--period", "-p",
        type=int,
        default=20,
        help="Lookback period in trading days for avg volume (default: 20)",
    )
    parser.add_argument(
        "--threshold", "-th",
        type=float,
        default=1.5,
        help="Minimum RVOL to display (default: 1.5)",
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Show all tickers regardless of threshold",
    )

    args = parser.parse_args()

    # Resolve ticker list
    if args.file:
        with open(args.file) as f:
            tickers = [line.strip().upper() for line in f if line.strip()]
    elif args.tickers:
        tickers = [t.upper() for t in args.tickers]
    else:
        tickers = DEFAULT_TICKERS

    threshold = 0.0 if args.all else args.threshold

    # Run scanner
    df = fetch_rvol_data(tickers, lookback_days=args.period)
    df.attrs["lookback"] = args.period
    display_results(df, threshold)


if __name__ == "__main__":
    main()