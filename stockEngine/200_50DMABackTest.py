from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

tickers = ["TITAN.NS", "HDFCBANK.NS", "TCS.NS"]
period = "5y"
interval = "1d"
initial_capital = 100000.0
cost_per_trade = 0.001  # 0.10% cost per BUY/SELL crossover
force_refresh = False  # Set to True if you want to re-download from yfinance

DATA_DIR = Path("data")


def get_csv_path(ticker: str, period: str, interval: str) -> Path:
    """Create a clean file path like data/TITAN_NS_5y_1d.csv."""
    clean_ticker = ticker.replace(".", "_")
    return DATA_DIR / f"{clean_ticker}_{period}_{interval}.csv"


def load_or_fetch_stock_data(
    ticker: str,
    period: str = "5y",
    interval: str = "1d",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Load stock data from local CSV if available; otherwise fetch from yfinance
    and save it to the data/ folder for future reuse.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = get_csv_path(ticker, period, interval)

    if csv_path.exists() and not force_refresh:
        print(f"Loading cached data for {ticker} from {csv_path}...")
        return pd.read_csv(csv_path, index_col=0, parse_dates=True)

    print(f"Downloading {ticker} ({period}, {interval}) from yfinance...")
    df = yf.download(ticker, period=period, interval=interval, progress=False)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    df.index.name = "Date"
    df.to_csv(csv_path)
    print(f"Saved {len(df)} rows to {csv_path}")
    return df


for ticker_symbol in tickers:
    print(f"\nGenerating 5-year 50/200 DMA chart for {ticker_symbol}...")

    # 1. Load from local CSV if already saved, else fetch & save from yfinance
    df = load_or_fetch_stock_data(
        ticker_symbol,
        period=period,
        interval=interval,
        force_refresh=force_refresh,
    )

    # 2. Moving averages, signals (fast 50-DMA > slow 200-DMA), and crossovers
    df["DMA_50"] = df["Close"].rolling(window=50).mean()
    df["DMA_200"] = df["Close"].rolling(window=200).mean()
    df["Signal"] = np.where(df["DMA_50"] > df["DMA_200"], 1.0, 0.0)
    df["Position"] = df["Signal"].diff()

    # 3. Returns and portfolio simulation (with 0.10% cost per trade)
    df["Market_Return"] = df["Close"].pct_change().fillna(0.0)
    gross_return = df["Market_Return"] * df["Signal"].shift(1).fillna(0.0)
    trade_occurred = (df["Position"].abs() == 1.0).astype(float)
    df["Strategy_Return"] = gross_return - (trade_occurred * cost_per_trade)

    df["Buy_Hold_Portfolio"] = initial_capital * (1 + df["Market_Return"]).cumprod()
    df["Strategy_Portfolio"] = initial_capital * (1 + df["Strategy_Return"]).cumprod()

    buy_signals = df[df["Position"] == 1.0]
    sell_signals = df[df["Position"] == -1.0]

    # 4. Two-panel chart: Top = Price + DMAs + Crossovers, Bottom = Portfolio Value
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]}
    )

    # Top panel
    ax1.plot(df.index, df["Close"], label="Close Price", color="black", linewidth=1.3, alpha=0.85)
    ax1.plot(df.index, df["DMA_50"], label="50-Day DMA", color="tab:orange", linewidth=1.2)
    ax1.plot(df.index, df["DMA_200"], label="200-Day DMA", color="tab:blue", linewidth=1.2)

    ax1.scatter(
        buy_signals.index,
        buy_signals["Close"],
        marker="^",
        color="green",
        s=70,
        zorder=5,
        label="BUY Crossover (50 > 200)",
    )
    ax1.scatter(
        sell_signals.index,
        sell_signals["Close"],
        marker="v",
        color="red",
        s=70,
        zorder=5,
        label="SELL Crossover (50 < 200)",
    )

    ax1.set_title(
        f"{ticker_symbol} — 50/200 DMA Crossover & Backtest (5 Years)",
        fontsize=13,
        fontweight="bold",
    )
    ax1.set_ylabel("Price (₹)")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Bottom panel
    ax2.plot(
        df.index,
        df["Strategy_Portfolio"],
        label="50/200 DMA Strategy (After 0.1% Cost)",
        color="tab:purple",
        linewidth=1.6,
    )
    ax2.plot(
        df.index,
        df["Buy_Hold_Portfolio"],
        label="Buy & Hold",
        color="tab:gray",
        linewidth=1.4,
        linestyle="--",
    )

    ax2.set_ylabel("Portfolio Value (₹)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left")
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    filename = f"{ticker_symbol.replace('.', '_')}_50_200_dma_backtest_5y.png"
    plt.savefig(filename, dpi=300)
    plt.show()
    print(f"Saved chart: {filename}")