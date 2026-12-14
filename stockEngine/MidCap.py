from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

tickers = ["TRENT.NS", "PERSISTENT.NS", "POLYCAB.NS"]
period = "5y"
interval = "1d"
initial_capital = 100000.0
cost_per_trade = 0.001  # 0.10% cost per BUY/SELL crossover
force_refresh = False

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
    """Load stock data from local CSV if cached; otherwise fetch via yfinance."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = get_csv_path(ticker, period, interval)

    if csv_path.exists() and not force_refresh:
        return pd.read_csv(csv_path, index_col=0, parse_dates=True)

    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    df.index.name = "Date"
    df.to_csv(csv_path)
    return df


def compute_max_drawdown_pct(equity_curve: pd.Series) -> float:
    """Return worst peak-to-trough percentage drop (negative number)."""
    running_peak = equity_curve.cummax()
    drawdown = (equity_curve - running_peak) / running_peak
    return float(drawdown.min() * 100.0)


def simulate_dma_crossover(
    df: pd.DataFrame,
    fast_window: int,
    slow_window: int,
    capital: float,
    trade_cost: float,
) -> dict:
    """Simulate a fast/slow DMA crossover with next-bar execution and trade costs."""
    fast_ma = df["Close"].rolling(window=fast_window).mean()
    slow_ma = df["Close"].rolling(window=slow_window).mean()

    signal = np.where(fast_ma > slow_ma, 1.0, 0.0)
    position = pd.Series(signal, index=df.index).diff().fillna(0.0)

    market_ret = df["Close"].pct_change().fillna(0.0)
    invested_prev_day = pd.Series(signal, index=df.index).shift(1).fillna(0.0)
    trade_flag = (position.abs() == 1.0).astype(float)

    strategy_ret = (market_ret * invested_prev_day) - (trade_flag * trade_cost)
    equity = capital * (1.0 + strategy_ret).cumprod()

    final_value = float(equity.iloc[-1])
    total_return_pct = ((final_value - capital) / capital) * 100.0
    max_dd_pct = compute_max_drawdown_pct(equity)
    num_trades = int(trade_flag.sum())

    return {
        "final_value": final_value,
        "return_pct": total_return_pct,
        "max_dd_pct": max_dd_pct,
        "trades": num_trades,
    }


def evaluate_buy_and_hold(df: pd.DataFrame, capital: float) -> dict:
    """Simulate passive Buy & Hold from day one."""
    market_ret = df["Close"].pct_change().fillna(0.0)
    equity = capital * (1.0 + market_ret).cumprod()

    final_value = float(equity.iloc[-1])
    total_return_pct = ((final_value - capital) / capital) * 100.0
    max_dd_pct = compute_max_drawdown_pct(equity)

    return {
        "final_value": final_value,
        "return_pct": total_return_pct,
        "max_dd_pct": max_dd_pct,
        "trades": 1,  # Initial buy only
    }


rows = []

for ticker_symbol in tickers:
    df = load_or_fetch_stock_data(
        ticker_symbol,
        period=period,
        interval=interval,
        force_refresh=force_refresh,
    )

    bh = evaluate_buy_and_hold(df, initial_capital)
    dma_20_50 = simulate_dma_crossover(df, 20, 50, initial_capital, cost_per_trade)
    dma_50_200 = simulate_dma_crossover(df, 50, 200, initial_capital, cost_per_trade)

    strategies = [
        ("Buy & Hold", bh),
        ("20/50 DMA", dma_20_50),
        ("50/200 DMA", dma_50_200),
    ]

    for strategy_name, metrics in strategies:
        rows.append(
            {
                "Stock": ticker_symbol,
                "Strategy": strategy_name,
                "Final Value (INR)": round(metrics["final_value"], 2),
                "Return (%)": round(metrics["return_pct"], 2),
                "vs Buy&Hold (%)": round(metrics["return_pct"] - bh["return_pct"], 2),
                "Max Drawdown (%)": round(metrics["max_dd_pct"], 2),
                "Trades": metrics["trades"],
            }
        )

summary_df = pd.DataFrame(rows)
print("\n=== 5-Year Backtest Comparison Table ===")
print(summary_df.to_string(index=False))

summary_df.to_csv("dma_comparison_summary_5y.csv", index=False)
print("\nSaved table to dma_comparison_summary_5y.csv")