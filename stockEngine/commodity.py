from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

# NSE commodity ETF proxies for Gold and Silver
commodity_tickers = ["GOLDBEES.NS", "SILVERBEES.NS"]

period = "5y"
interval = "1d"
initial_capital = 100000.0
cost_per_trade = 0.001  # 0.10% cost per BUY/SELL crossover
force_refresh = False

DATA_DIR = Path("data")


def get_csv_path(ticker: str, period: str, interval: str) -> Path:
  clean_ticker = ticker.replace(".", "_")
  return DATA_DIR / f"{clean_ticker}_{period}_{interval}.csv"


def load_or_fetch_data(
    ticker: str,
    period: str = "5y",
    interval: str = "1d",
    force_refresh: bool = False,
) -> pd.DataFrame:
  DATA_DIR.mkdir(parents=True, exist_ok=True)
  csv_path = get_csv_path(ticker, period, interval)

  if csv_path.exists() and not force_refresh:
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    if not df.empty:
      return df

  df = yf.download(ticker, period=period, interval=interval, progress=False)
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.droplevel(1)

  df.index.name = "Date"
  df.to_csv(csv_path)
  return df


def compute_max_drawdown_pct(equity_curve: pd.Series) -> float:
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
  return {
      "final_value": final_value,
      "return_pct": ((final_value - capital) / capital) * 100.0,
      "max_dd_pct": compute_max_drawdown_pct(equity),
      "trades": int(trade_flag.sum()),
      "start_date": df.index[0].strftime("%Y-%m-%d"),
      "end_date": df.index[-1].strftime("%Y-%m-%d"),
      "rows": len(df),
  }


def evaluate_buy_and_hold(df: pd.DataFrame, capital: float) -> dict:
  market_ret = df["Close"].pct_change().fillna(0.0)
  equity = capital * (1.0 + market_ret).cumprod()

  final_value = float(equity.iloc[-1])
  return {
      "final_value": final_value,
      "return_pct": ((final_value - capital) / capital) * 100.0,
      "max_dd_pct": compute_max_drawdown_pct(equity),
      "trades": 1,
      "start_date": df.index[0].strftime("%Y-%m-%d"),
      "end_date": df.index[-1].strftime("%Y-%m-%d"),
      "rows": len(df),
  }


rows = []

for ticker_symbol in commodity_tickers:
  df = load_or_fetch_data(
      ticker_symbol,
      period=period,
      interval=interval,
      force_refresh=force_refresh,
  )

  bh = evaluate_buy_and_hold(df, initial_capital)
  dma_20_50 = simulate_dma_crossover(df, 20, 50, initial_capital, cost_per_trade)
  dma_50_200 = simulate_dma_crossover(
      df, 50, 200, initial_capital, cost_per_trade
  )

  print(
      f"{ticker_symbol}: {bh['rows']} daily bars ({bh['start_date']} to"
      f" {bh['end_date']})"
  )

  for strategy_name, metrics in [
      ("Buy & Hold", bh),
      ("20/50 DMA", dma_20_50),
      ("50/200 DMA", dma_50_200),
  ]:
    rows.append({
        "Commodity ETF": ticker_symbol,
        "Strategy": strategy_name,
        "Final Value (INR)": round(metrics["final_value"], 2),
        "Return (%)": round(metrics["return_pct"], 2),
        "vs Buy&Hold (%)": round(metrics["return_pct"] - bh["return_pct"], 2),
        "Max Drawdown (%)": round(metrics["max_dd_pct"], 2),
        "Trades": metrics["trades"],
    })

commodity_df = pd.DataFrame(rows)
print("\n=== Commodity Backtest Comparison Table (Gold & Silver ETFs) ===")
print(commodity_df.to_string(index=False))

commodity_df.to_csv("commodity_dma_comparison.csv", index=False)
print("\nSaved table to commodity_dma_comparison.csv")