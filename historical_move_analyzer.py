"""
Historical Move Analyzer
=========================
Analyzes historical price action for any ticker to reveal patterns,
distributions, streaks, and statistical probabilities.

Requirements:
    pip install yfinance pandas numpy tabulate matplotlib

Usage:
    python historical_move_analyzer.py TSLA
    python historical_move_analyzer.py NVDA --period 2y --export
    python historical_move_analyzer.py SPY --period 5y --charts
"""

import argparse
import sys
import os
from datetime import datetime

try:
    import yfinance as yf
except ImportError:
    sys.exit("Missing: pip install yfinance")

try:
    import pandas as pd
    import numpy as np
except ImportError:
    sys.exit("Missing: pip install pandas numpy")

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ── Helpers ──────────────────────────────────────────────────────────

def pct(val: float) -> str:
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.2f}%"


def fmt_dollars(val: float) -> str:
    sign = "+" if val > 0 else ""
    return f"{sign}${val:,.2f}"


def section(title: str, width: int = 70):
    print(f"\n{'─'*width}")
    print(f"  {title}")
    print(f"{'─'*width}")


# ── Core Analysis Functions ──────────────────────────────────────────

def compute_daily_stats(df: pd.DataFrame) -> dict:
    """Basic daily return statistics."""
    returns = df["daily_return"]
    return {
        "trading_days": len(df),
        "mean_return": returns.mean(),
        "median_return": returns.median(),
        "std_dev": returns.std(),
        "skewness": returns.skew(),
        "kurtosis": returns.kurtosis(),
        "best_day": returns.max(),
        "best_day_date": df.loc[returns.idxmax(), "Date"] if "Date" in df.columns else returns.idxmax(),
        "worst_day": returns.min(),
        "worst_day_date": df.loc[returns.idxmin(), "Date"] if "Date" in df.columns else returns.idxmin(),
        "pct_green_days": (returns > 0).mean() * 100,
        "pct_red_days": (returns < 0).mean() * 100,
        "pct_flat_days": (returns == 0).mean() * 100,
        "avg_green_move": returns[returns > 0].mean() if (returns > 0).any() else 0,
        "avg_red_move": returns[returns < 0].mean() if (returns < 0).any() else 0,
    }


def compute_range_stats(df: pd.DataFrame) -> dict:
    """Intraday range analysis (high-low)."""
    ranges = df["intraday_range_pct"]
    return {
        "avg_range": ranges.mean(),
        "median_range": ranges.median(),
        "max_range": ranges.max(),
        "max_range_date": df.loc[ranges.idxmax(), "Date"] if "Date" in df.columns else ranges.idxmax(),
        "min_range": ranges.min(),
        "p25_range": ranges.quantile(0.25),
        "p75_range": ranges.quantile(0.75),
        "p90_range": ranges.quantile(0.90),
        "p95_range": ranges.quantile(0.95),
    }


def compute_gap_stats(df: pd.DataFrame) -> dict:
    """Overnight gap analysis (open vs prev close)."""
    gaps = df["gap_pct"].dropna()
    if gaps.empty:
        return {}
    return {
        "avg_gap": gaps.mean(),
        "avg_gap_up": gaps[gaps > 0].mean() if (gaps > 0).any() else 0,
        "avg_gap_down": gaps[gaps < 0].mean() if (gaps < 0).any() else 0,
        "max_gap_up": gaps.max(),
        "max_gap_down": gaps.min(),
        "pct_gap_up": (gaps > 0).mean() * 100,
        "pct_gap_down": (gaps < 0).mean() * 100,
        "gap_fill_rate_up": _gap_fill_rate(df, direction="up"),
        "gap_fill_rate_down": _gap_fill_rate(df, direction="down"),
    }


def _gap_fill_rate(df: pd.DataFrame, direction: str = "up") -> float:
    """% of gaps that get filled during the same session."""
    filled = 0
    total = 0
    for i in range(1, len(df)):
        prev_close = df["Close"].iloc[i - 1]
        row = df.iloc[i]
        gap = ((row["Open"] - prev_close) / prev_close) * 100

        if direction == "up" and gap > 0.1:
            total += 1
            if row["Low"] <= prev_close:
                filled += 1
        elif direction == "down" and gap < -0.1:
            total += 1
            if row["High"] >= prev_close:
                filled += 1

    return (filled / total * 100) if total > 0 else 0.0


def compute_streaks(df: pd.DataFrame) -> dict:
    """Winning/losing streak analysis."""
    returns = df["daily_return"]
    green = (returns > 0).astype(int)
    red = (returns < 0).astype(int)

    def max_streak(series):
        streak = 0
        max_s = 0
        for val in series:
            if val:
                streak += 1
                max_s = max(max_s, streak)
            else:
                streak = 0
        return max_s

    def avg_streak(series):
        streaks = []
        current = 0
        for val in series:
            if val:
                current += 1
            else:
                if current > 0:
                    streaks.append(current)
                current = 0
        if current > 0:
            streaks.append(current)
        return np.mean(streaks) if streaks else 0

    return {
        "max_green_streak": max_streak(green),
        "max_red_streak": max_streak(red),
        "avg_green_streak": avg_streak(green),
        "avg_red_streak": avg_streak(red),
    }


def compute_move_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Bucket daily moves into ranges and show frequency."""
    returns = df["daily_return"]
    bins = [-np.inf, -10, -5, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 5, 10, np.inf]
    labels = [
        "< -10%", "-10 to -5%", "-5 to -3%", "-3 to -2%", "-2 to -1%",
        "-1 to -0.5%", "-0.5 to 0%", "0 to +0.5%", "+0.5 to +1%",
        "+1 to +2%", "+2 to +3%", "+3 to +5%", "+5 to +10%", "> +10%"
    ]
    cats = pd.cut(returns, bins=bins, labels=labels, right=True)
    dist = cats.value_counts().reindex(labels).fillna(0).astype(int)
    dist_df = dist.reset_index()
    dist_df.columns = ["Range", "Days"]
    dist_df["Freq %"] = (dist_df["Days"] / len(returns) * 100).round(1)
    dist_df["Cumul %"] = dist_df["Freq %"].cumsum().round(1)
    return dist_df


def compute_day_of_week(df: pd.DataFrame) -> pd.DataFrame:
    """Average return and win rate by day of week."""
    if "Date" in df.columns:
        df = df.copy()
        df["dow"] = pd.to_datetime(df["Date"]).dt.day_name()
    else:
        df = df.copy()
        df["dow"] = df.index.day_name()

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    grouped = df.groupby("dow")["daily_return"].agg(
        Avg_Return="mean",
        Median="median",
        Win_Rate=lambda x: (x > 0).mean() * 100,
        Avg_Green=lambda x: x[x > 0].mean() if (x > 0).any() else 0,
        Avg_Red=lambda x: x[x < 0].mean() if (x < 0).any() else 0,
        Count="count",
    ).round(2)
    grouped = grouped.reindex(day_order).dropna()
    return grouped


def compute_monthly_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """Average return and win rate by month."""
    if "Date" in df.columns:
        df = df.copy()
        df["month"] = pd.to_datetime(df["Date"]).dt.month
    else:
        df = df.copy()
        df["month"] = df.index.month

    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    grouped = df.groupby("month")["daily_return"].agg(
        Avg_Return="mean",
        Median="median",
        Win_Rate=lambda x: (x > 0).mean() * 100,
        Std_Dev="std",
        Count="count",
    ).round(2)
    grouped.index = grouped.index.map(month_names)
    return grouped


def compute_post_big_move(df: pd.DataFrame, threshold: float = 3.0) -> dict:
    """What happens the day after a big move?"""
    returns = df["daily_return"].values
    after_big_up = []
    after_big_down = []

    for i in range(len(returns) - 1):
        if returns[i] >= threshold:
            after_big_up.append(returns[i + 1])
        elif returns[i] <= -threshold:
            after_big_down.append(returns[i + 1])

    result = {"threshold": threshold}

    if after_big_up:
        after_big_up = np.array(after_big_up)
        result["after_big_up_count"] = len(after_big_up)
        result["after_big_up_avg"] = after_big_up.mean()
        result["after_big_up_green_pct"] = (after_big_up > 0).mean() * 100
    else:
        result["after_big_up_count"] = 0

    if after_big_down:
        after_big_down = np.array(after_big_down)
        result["after_big_down_count"] = len(after_big_down)
        result["after_big_down_avg"] = after_big_down.mean()
        result["after_big_down_green_pct"] = (after_big_down > 0).mean() * 100
    else:
        result["after_big_down_count"] = 0

    return result


def compute_volatility_regimes(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Rolling volatility to identify regimes."""
    df = df.copy()
    df["rolling_vol"] = df["daily_return"].rolling(window).std() * np.sqrt(252)
    df["rolling_vol_pct"] = df["rolling_vol"]
    return df


def compute_top_moves(df: pd.DataFrame, n: int = 10) -> tuple:
    """Top N biggest up and down days."""
    sorted_up = df.nlargest(n, "daily_return")[["Date", "Open", "Close", "daily_return", "Volume"]].copy()
    sorted_down = df.nsmallest(n, "daily_return")[["Date", "Open", "Close", "daily_return", "Volume"]].copy()
    sorted_up["daily_return"] = sorted_up["daily_return"].apply(pct)
    sorted_down["daily_return"] = sorted_down["daily_return"].apply(pct)
    sorted_up["Volume"] = sorted_up["Volume"].apply(lambda x: f"{x/1e6:.1f}M")
    sorted_down["Volume"] = sorted_down["Volume"].apply(lambda x: f"{x/1e6:.1f}M")
    sorted_up.columns = ["Date", "Open", "Close", "Move", "Volume"]
    sorted_down.columns = ["Date", "Open", "Close", "Move", "Volume"]
    return sorted_up.reset_index(drop=True), sorted_down.reset_index(drop=True)


def compute_probability_table(df: pd.DataFrame) -> pd.DataFrame:
    """Probability of moving ±X% or more on any given day."""
    returns = df["daily_return"].abs()
    thresholds = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 7, 10]
    rows = []
    for t in thresholds:
        prob = (returns >= t).mean() * 100
        up_prob = (df["daily_return"] >= t).mean() * 100
        down_prob = (df["daily_return"] <= -t).mean() * 100
        rows.append({
            "Move Size": f"≥ {t}%",
            "Either Dir %": round(prob, 1),
            "Up %": round(up_prob, 1),
            "Down %": round(down_prob, 1),
            "~1 in N days": int(round(1 / (prob / 100))) if prob > 0 else "rare",
        })
    return pd.DataFrame(rows)


# ── Chart Generation ─────────────────────────────────────────────────

def generate_charts(df: pd.DataFrame, ticker: str, output_dir: str):
    """Generate analysis charts and save to disk."""
    if not HAS_MPL:
        print("  [!] matplotlib not installed — skipping charts")
        return

    os.makedirs(output_dir, exist_ok=True)
    returns = df["daily_return"]

    # 1. Return distribution histogram
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(returns, bins=80, color="#2196F3", edgecolor="white", alpha=0.85)
    ax.axvline(returns.mean(), color="red", linestyle="--", label=f"Mean: {returns.mean():.2f}%")
    ax.axvline(0, color="gray", linestyle="-", alpha=0.5)
    ax.set_title(f"{ticker} — Daily Return Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Daily Return (%)")
    ax.set_ylabel("Frequency")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{ticker}_return_distribution.png"), dpi=150)
    plt.close()

    # 2. Rolling volatility
    vol_df = compute_volatility_regimes(df)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                     gridspec_kw={"height_ratios": [2, 1]})
    dates = pd.to_datetime(vol_df["Date"]) if "Date" in vol_df.columns else vol_df.index
    ax1.plot(dates, vol_df["Close"], color="#333", linewidth=0.8)
    ax1.set_title(f"{ticker} — Price & Rolling 20-Day Annualized Volatility", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Price ($)")

    ax2.fill_between(dates, vol_df["rolling_vol"], alpha=0.4, color="#FF5722")
    ax2.plot(dates, vol_df["rolling_vol"], color="#FF5722", linewidth=0.8)
    ax2.set_ylabel("Annualized Vol (%)")
    ax2.set_xlabel("Date")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{ticker}_volatility.png"), dpi=150)
    plt.close()

    # 3. Day of week heatmap (bar chart)
    dow = compute_day_of_week(df)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    colors = ["#4CAF50" if v > 0 else "#F44336" for v in dow["Avg_Return"]]
    ax1.bar(dow.index, dow["Avg_Return"], color=colors)
    ax1.set_title("Avg Return by Day of Week", fontweight="bold")
    ax1.set_ylabel("Avg Return (%)")
    ax1.axhline(0, color="gray", linewidth=0.5)

    ax2.bar(dow.index, dow["Win_Rate"], color="#2196F3")
    ax2.axhline(50, color="gray", linestyle="--", linewidth=0.5)
    ax2.set_title("Win Rate by Day of Week", fontweight="bold")
    ax2.set_ylabel("Win Rate (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{ticker}_day_of_week.png"), dpi=150)
    plt.close()

    # 4. Monthly seasonality
    monthly = compute_monthly_seasonality(df)
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#4CAF50" if v > 0 else "#F44336" for v in monthly["Avg_Return"]]
    ax.bar(monthly.index, monthly["Avg_Return"], color=colors)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_title(f"{ticker} — Avg Daily Return by Month", fontsize=14, fontweight="bold")
    ax.set_ylabel("Avg Return (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{ticker}_monthly_seasonality.png"), dpi=150)
    plt.close()

    print(f"  Charts saved to: {output_dir}/")


# ── Display Functions ────────────────────────────────────────────────

def print_table(data, headers="keys", fmt="simple", showindex=False):
    if HAS_TABULATE:
        print(tabulate(data, headers=headers, tablefmt=fmt, showindex=showindex))
    elif isinstance(data, pd.DataFrame):
        print(data.to_string())
    else:
        for row in data:
            print("  ".join(str(v) for v in row.values()))


def display_full_report(df: pd.DataFrame, ticker: str):
    """Print the complete analysis report."""
    stats = compute_daily_stats(df)
    rng = compute_range_stats(df)
    gaps = compute_gap_stats(df)
    streaks = compute_streaks(df)
    dist = compute_move_distribution(df)
    dow = compute_day_of_week(df)
    monthly = compute_monthly_seasonality(df)
    prob = compute_probability_table(df)
    post = compute_post_big_move(df, threshold=3.0)
    top_up, top_down = compute_top_moves(df, n=10)

    last_price = df["Close"].iloc[-1]
    date_range = f"{df['Date'].iloc[0]} → {df['Date'].iloc[-1]}" if "Date" in df.columns else ""

    print(f"\n{'='*70}")
    print(f"  HISTORICAL MOVE ANALYZER — {ticker}")
    print(f"  {date_range}  |  {stats['trading_days']} trading days")
    print(f"  Last Price: ${last_price:,.2f}")
    print(f"{'='*70}")

    # ── Daily Return Stats ──
    section("DAILY RETURN STATISTICS")
    rows = [
        ["Mean Daily Return", pct(stats["mean_return"])],
        ["Median Daily Return", pct(stats["median_return"])],
        ["Std Deviation", f"{stats['std_dev']:.2f}%"],
        ["Annualized Volatility", f"{stats['std_dev'] * np.sqrt(252):.1f}%"],
        ["Skewness", f"{stats['skewness']:.3f}"],
        ["Kurtosis", f"{stats['kurtosis']:.3f}"],
        ["Best Day", f"{pct(stats['best_day'])}  ({stats['best_day_date']})"],
        ["Worst Day", f"{pct(stats['worst_day'])}  ({stats['worst_day_date']})"],
        ["Green Days", f"{stats['pct_green_days']:.1f}%"],
        ["Red Days", f"{stats['pct_red_days']:.1f}%"],
        ["Avg Green Move", pct(stats["avg_green_move"])],
        ["Avg Red Move", pct(stats["avg_red_move"])],
    ]
    print_table(rows, headers=["Metric", "Value"])

    # ── Intraday Range ──
    section("INTRADAY RANGE (High-Low)")
    rows = [
        ["Avg Range", f"{rng['avg_range']:.2f}%"],
        ["Median Range", f"{rng['median_range']:.2f}%"],
        ["25th Percentile", f"{rng['p25_range']:.2f}%"],
        ["75th Percentile", f"{rng['p75_range']:.2f}%"],
        ["90th Percentile", f"{rng['p90_range']:.2f}%"],
        ["95th Percentile", f"{rng['p95_range']:.2f}%"],
        ["Max Range", f"{rng['max_range']:.2f}%  ({rng['max_range_date']})"],
    ]
    print_table(rows, headers=["Metric", "Value"])

    # ── Gap Stats ──
    if gaps:
        section("OVERNIGHT GAP ANALYSIS")
        rows = [
            ["Avg Gap", pct(gaps["avg_gap"])],
            ["Avg Gap Up", pct(gaps["avg_gap_up"])],
            ["Avg Gap Down", pct(gaps["avg_gap_down"])],
            ["Max Gap Up", pct(gaps["max_gap_up"])],
            ["Max Gap Down", pct(gaps["max_gap_down"])],
            ["Gap Up Freq", f"{gaps['pct_gap_up']:.1f}%"],
            ["Gap Down Freq", f"{gaps['pct_gap_down']:.1f}%"],
            ["Gap Fill Rate (Up)", f"{gaps['gap_fill_rate_up']:.1f}%"],
            ["Gap Fill Rate (Down)", f"{gaps['gap_fill_rate_down']:.1f}%"],
        ]
        print_table(rows, headers=["Metric", "Value"])

    # ── Streaks ──
    section("STREAK ANALYSIS")
    rows = [
        ["Max Green Streak", f"{streaks['max_green_streak']} days"],
        ["Max Red Streak", f"{streaks['max_red_streak']} days"],
        ["Avg Green Streak", f"{streaks['avg_green_streak']:.1f} days"],
        ["Avg Red Streak", f"{streaks['avg_red_streak']:.1f} days"],
    ]
    print_table(rows, headers=["Metric", "Value"])

    # ── Move Distribution ──
    section("MOVE SIZE DISTRIBUTION")
    print_table(dist)

    # ── Probability Table ──
    section("MOVE PROBABILITY TABLE")
    print_table(prob)

    # ── Post Big Move ──
    section(f"AFTER A BIG MOVE (≥ {post['threshold']}%)")
    if post["after_big_up_count"] > 0:
        print(f"  After big UP days  ({post['after_big_up_count']} occurrences):")
        print(f"    → Avg next-day return: {pct(post['after_big_up_avg'])}")
        print(f"    → Next day green:      {post['after_big_up_green_pct']:.0f}%")
    else:
        print(f"  No days ≥ +{post['threshold']}% in this period.")
    if post["after_big_down_count"] > 0:
        print(f"  After big DOWN days ({post['after_big_down_count']} occurrences):")
        print(f"    → Avg next-day return: {pct(post['after_big_down_avg'])}")
        print(f"    → Next day green:      {post['after_big_down_green_pct']:.0f}%")
    else:
        print(f"  No days ≤ -{post['threshold']}% in this period.")

    # ── Day of Week ──
    section("DAY OF WEEK TENDENCIES")
    print_table(dow, showindex=True)

    # ── Monthly Seasonality ──
    section("MONTHLY SEASONALITY")
    print_table(monthly, showindex=True)

    # ── Top Moves ──
    section("TOP 10 UP DAYS")
    print_table(top_up)

    section("TOP 10 DOWN DAYS")
    print_table(top_down)


# ── Export ────────────────────────────────────────────────────────────

def export_csv(df: pd.DataFrame, ticker: str, output_dir: str):
    """Export enriched dataframe to CSV."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{ticker}_historical_moves.csv")
    export = df[["Date", "Open", "High", "Low", "Close", "Volume",
                  "daily_return", "intraday_range_pct", "gap_pct"]].copy()
    export.to_csv(path, index=False)
    print(f"\n  Data exported to: {path}")


# ── Main ─────────────────────────────────────────────────────────────

def fetch_and_prepare(ticker: str, period: str) -> pd.DataFrame:
    """Download data and compute derived columns."""
    print(f"\n  Fetching {ticker} data ({period}) …")
    df = yf.download(ticker, period=period, progress=False)

    if df.empty:
        sys.exit(f"  [!] No data returned for '{ticker}'. Check the ticker symbol.")

    # Flatten multi-index columns if needed
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

    # Derived columns
    df["daily_return"] = df["Close"].pct_change() * 100
    df["intraday_range_pct"] = ((df["High"] - df["Low"]) / df["Low"]) * 100
    df["gap_pct"] = ((df["Open"] - df["Close"].shift(1)) / df["Close"].shift(1)) * 100

    df = df.iloc[1:].reset_index(drop=True)  # drop first row (NaN from pct_change)
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Historical Move Analyzer — Deep-dive into price action"
    )
    parser.add_argument("ticker", type=str, help="Ticker symbol (e.g. TSLA, SPY)")
    parser.add_argument(
        "--period", "-p", type=str, default="1y",
        help="Data period: 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, max (default: 1y)",
    )
    parser.add_argument(
        "--charts", "-c", action="store_true",
        help="Generate charts (requires matplotlib)",
    )
    parser.add_argument(
        "--export", "-e", action="store_true",
        help="Export enriched data to CSV",
    )
    parser.add_argument(
        "--output-dir", "-o", type=str, default=".",
        help="Output directory for charts/CSV (default: current dir)",
    )

    args = parser.parse_args()
    ticker = args.ticker.upper()

    df = fetch_and_prepare(ticker, args.period)
    display_full_report(df, ticker)

    if args.charts:
        generate_charts(df, ticker, args.output_dir)

    if args.export:
        export_csv(df, ticker, args.output_dir)

    print()


if __name__ == "__main__":
    main()