from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# ==========================================
# 1. PAGE CONFIG & ASSET CATALOG
# ==========================================
st.set_page_config(
    page_title="DMA Algorithmic Backtest Engine",
    page_icon="📈",
    layout="wide",
)

ASSET_GROUPS = {
    "Large-Cap Stocks": ["TITAN.NS", "HDFCBANK.NS", "TCS.NS"],
    "Mid-Cap Stocks": ["TRENT.NS", "PERSISTENT.NS", "POLYCAB.NS"],
    "Small-Cap Stocks": ["RITES.NS", "SONACOMS.NS", "IDBI.NS"],
    "Commodities (ETFs)": ["GOLDBEES.NS", "SILVERBEES.NS"],
}

ALL_ASSETS = [
    (group, ticker)
    for group, tickers in ASSET_GROUPS.items()
    for ticker in tickers
]

DATA_DIR = Path("data")


# ==========================================
# 2. DATA LOADER WITH LOCAL CSV CACHE
# ==========================================
def get_csv_path(ticker: str, period: str, interval: str) -> Path:
    clean_ticker = ticker.strip().upper().replace(".", "_")
    return DATA_DIR / f"{clean_ticker}_{period}_{interval}.csv"


@st.cache_data(show_spinner=False)
def load_or_fetch_data(
    ticker: str,
    period: str = "5y",
    interval: str = "1d",
    force_refresh: bool = False,
) -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ticker = ticker.strip().upper()
    csv_path = get_csv_path(ticker, period, interval)

    if csv_path.exists() and not force_refresh:
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        if not df.empty and "Close" in df.columns:
            return df

    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    df.index.name = "Date"
    df.to_csv(csv_path)
    return df


# ==========================================
# 3. BACKTEST ENGINE FUNCTIONS
# ==========================================
def compute_max_drawdown_pct(equity_curve: pd.Series) -> float:
    running_peak = equity_curve.cummax()
    drawdown = (equity_curve - running_peak) / running_peak
    return float(drawdown.min() * 100.0)


def evaluate_buy_and_hold(df: pd.DataFrame, capital: float) -> dict:
    market_ret = df["Close"].pct_change().fillna(0.0)
    equity = capital * (1.0 + market_ret).cumprod()
    final_value = float(equity.iloc[-1])

    return {
        "final_value": final_value,
        "return_pct": ((final_value - capital) / capital) * 100.0,
        "max_dd_pct": compute_max_drawdown_pct(equity),
        "trades": 1,
        "equity": equity,
    }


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
    signal_series = pd.Series(signal, index=df.index)
    position_change = signal_series.diff().fillna(0.0)

    market_ret = df["Close"].pct_change().fillna(0.0)
    invested_prev_day = signal_series.shift(1).fillna(0.0)
    trade_flag = (position_change.abs() == 1.0).astype(float)

    strategy_ret = (market_ret * invested_prev_day) - (trade_flag * trade_cost)
    equity = capital * (1.0 + strategy_ret).cumprod()
    final_value = float(equity.iloc[-1])

    return {
        "final_value": final_value,
        "return_pct": ((final_value - capital) / capital) * 100.0,
        "max_dd_pct": compute_max_drawdown_pct(equity),
        "trades": int(trade_flag.sum()),
        "equity": equity,
        "fast_ma": fast_ma,
        "slow_ma": slow_ma,
        "position_change": position_change,
    }


def run_single_asset_backtest(
    df: pd.DataFrame,
    capital: float,
    trade_cost: float,
    fast_a: int = 20,
    slow_a: int = 50,
    fast_b: int = 50,
    slow_b: int = 200,
) -> tuple[pd.DataFrame, dict]:
    bh = evaluate_buy_and_hold(df, capital)
    dma_fast = simulate_dma_crossover(df, fast_a, slow_a, capital, trade_cost)
    dma_slow = simulate_dma_crossover(df, fast_b, slow_b, capital, trade_cost)

    rows = []
    for label, res in [
        ("Buy & Hold", bh),
        (f"{fast_a}/{slow_a} DMA", dma_fast),
        (f"{fast_b}/{slow_b} DMA", dma_slow),
    ]:
        rows.append(
            {
                "Strategy": label,
                "Final Value (INR)": round(res["final_value"], 2),
                "Return (%)": round(res["return_pct"], 2),
                "vs Buy&Hold (%)": round(res["return_pct"] - bh["return_pct"], 2),
                "Max Drawdown (%)": round(res["max_dd_pct"], 2),
                "Trades": res["trades"],
            }
        )

    summary_df = pd.DataFrame(rows)
    details = {"bh": bh, "dma_fast": dma_fast, "dma_slow": dma_slow}
    return summary_df, details


# ==========================================
# 4. SIDEBAR CONTROLS
# ==========================================
st.sidebar.title("⚙️ Backtest Controls")

asset_mode = st.sidebar.radio(
    "Asset Selection Mode",
    ["Researched Portfolio", "Custom NSE Ticker"],
)

if asset_mode == "Researched Portfolio":
    selected_group = st.sidebar.selectbox(
        "Asset Category",
        list(ASSET_GROUPS.keys()),
    )
    selected_ticker = st.sidebar.selectbox(
        "Select Ticker",
        ASSET_GROUPS[selected_group],
    )
else:
    selected_group = "Custom Ticker"
    selected_ticker = st.sidebar.text_input(
        "Enter Yahoo Finance Ticker",
        value="INFY.NS",
        help="Examples: INFY.NS, RELIANCE.NS, TATAMOTORS.NS, GOLDBEES.NS",
    ).strip().upper()

st.sidebar.divider()
period = st.sidebar.selectbox("Backtest Period", ["5y", "3y", "2y", "10y"], index=0)
initial_capital = st.sidebar.number_input(
    "Initial Capital (INR)",
    min_value=10000.0,
    max_value=10000000.0,
    value=100000.0,
    step=10000.0,
)
cost_pct = st.sidebar.slider(
    "Transaction Cost per Trade (%)",
    min_value=0.00,
    max_value=0.50,
    value=0.10,
    step=0.05,
)
trade_cost = cost_pct / 100.0

st.sidebar.divider()
st.sidebar.subheader("Custom Strategy Parameters")
custom_fast = st.sidebar.number_input("Fast DMA Window (days)", 5, 100, 50)
custom_slow = st.sidebar.number_input("Slow DMA Window (days)", 20, 300, 200)
force_refresh = st.sidebar.checkbox("Force Refresh Yahoo Finance Data", value=False)


# ==========================================
# 5. MAIN HEADER & NAVIGATION TABS
# ==========================================
st.title("📈 DMA Algorithmic Trading & Backtest Dashboard")
st.caption(
    "Empirical evaluation of Buy & Hold vs. Dual Moving Average (20/50 & 50/200 DMA) "
    "across Large-Cap, Mid-Cap, Small-Cap Equities, and Gold/Silver ETFs."
)

tab1, tab2, tab3 = st.tabs(
    [
        "🔍 Single Asset Explorer",
        "📊 All 11 Researched Assets (Master Study)",
        "📖 Research Findings & Methodology",
    ]
)


# ==========================================
# TAB 1: SINGLE ASSET EXPLORER
# ==========================================
with tab1:
    if not selected_ticker:
        st.warning("Please enter a valid ticker symbol in the sidebar.")
    else:
        with st.spinner(f"Loading {selected_ticker} ({period})..."):
            df = load_or_fetch_data(
                selected_ticker,
                period=period,
                interval="1d",
                force_refresh=force_refresh,
            )

        if df.empty:
            st.error(
                f"Could not fetch data for '{selected_ticker}'. "
                "Check the ticker symbol (e.g., TCS.NS) and your internet connection."
            )
        else:
            summary_df, details = run_single_asset_backtest(
                df,
                capital=initial_capital,
                trade_cost=trade_cost,
                fast_a=20,
                slow_a=50,
                fast_b=int(custom_fast),
                slow_b=int(custom_slow),
            )

            start_str = df.index[0].strftime("%Y-%m-%d")
            end_str = df.index[-1].strftime("%Y-%m-%d")
            st.subheader(f"{selected_ticker} ({selected_group})")
            st.write(f"**Data Window:** `{start_str}` to `{end_str}` ({len(df)} trading days)")

            # Top KPI Cards
            bh_row = summary_df.iloc[0]
            fast_row = summary_df.iloc[1]
            slow_row = summary_df.iloc[2]

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric(
                    label="Buy & Hold Final Value",
                    value=f"₹{bh_row['Final Value (INR)']:,.2f}",
                    delta=f"{bh_row['Return (%)']:.2f}% | Max DD: {bh_row['Max Drawdown (%)']:.2f}%",
                )
            with c2:
                st.metric(
                    label="20/50 DMA Final Value",
                    value=f"₹{fast_row['Final Value (INR)']:,.2f}",
                    delta=f"{fast_row['vs Buy&Hold (%)']:+.2f}% vs B&H | {fast_row['Trades']} trades",
                )
            with c3:
                st.metric(
                    label=f"{int(custom_fast)}/{int(custom_slow)} DMA Final Value",
                    value=f"₹{slow_row['Final Value (INR)']:,.2f}",
                    delta=f"{slow_row['vs Buy&Hold (%)']:+.2f}% vs B&H | {slow_row['Trades']} trades",
                )

            # Results Table
            st.markdown("### Strategy Comparison Table")
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            # Chart 1: Equity Curve Comparison
            st.markdown("### Portfolio Equity Curve (INR)")
            fig_eq = go.Figure()
            fig_eq.add_trace(
                go.Scatter(
                    x=df.index,
                    y=details["bh"]["equity"],
                    name="Buy & Hold",
                    line=dict(width=2.5, color="#1f77b4"),
                )
            )
            fig_eq.add_trace(
                go.Scatter(
                    x=df.index,
                    y=details["dma_fast"]["equity"],
                    name="20/50 DMA",
                    line=dict(width=2, color="#ff7f0e"),
                )
            )
            fig_eq.add_trace(
                go.Scatter(
                    x=df.index,
                    y=details["dma_slow"]["equity"],
                    name=f"{int(custom_fast)}/{int(custom_slow)} DMA",
                    line=dict(width=2.5, color="#2ca02c"),
                )
            )
            fig_eq.update_layout(
                height=420,
                xaxis_title="Date",
                yaxis_title="Portfolio Value (INR)",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_eq, use_container_width=True)

            # Chart 2: Price + Moving Averages + Buy/Sell Markers
            st.markdown(
                f"### Price Action & {int(custom_fast)}/{int(custom_slow)} DMA Crossover Signals"
            )
            slow_res = details["dma_slow"]
            buys = df[slow_res["position_change"] == 1.0]
            sells = df[slow_res["position_change"] == -1.0]

            fig_price = go.Figure()
            fig_price.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["Close"],
                    name="Close Price",
                    line=dict(color="#4a5568", width=1.8),
                )
            )
            fig_price.add_trace(
                go.Scatter(
                    x=df.index,
                    y=slow_res["fast_ma"],
                    name=f"{int(custom_fast)} DMA",
                    line=dict(color="#2b6cb0", width=1.5),
                )
            )
            fig_price.add_trace(
                go.Scatter(
                    x=df.index,
                    y=slow_res["slow_ma"],
                    name=f"{int(custom_slow)} DMA",
                    line=dict(color="#d69e2e", width=1.8),
                )
            )
            fig_price.add_trace(
                go.Scatter(
                    x=buys.index,
                    y=buys["Close"],
                    mode="markers",
                    name="BUY Signal",
                    marker=dict(symbol="triangle-up", size=11, color="#16a34a"),
                )
            )
            fig_price.add_trace(
                go.Scatter(
                    x=sells.index,
                    y=sells["Close"],
                    mode="markers",
                    name="SELL Signal (Exit to Cash)",
                    marker=dict(symbol="triangle-down", size=11, color="#dc2626"),
                )
            )
            fig_price.update_layout(
                height=440,
                xaxis_title="Date",
                yaxis_title="Price (INR)",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_price, use_container_width=True)


# ==========================================
# TAB 2: MASTER 11-ASSET BENCHMARK
# ==========================================
with tab2:
    st.subheader("Full Multi-Asset Study (Large-Cap, Mid-Cap, Small-Cap & Commodities)")
    st.write(
        "Runs the standardized backtest across all **11 researched tickers** simultaneously "
        "to compare returns, max drawdowns, and trade counts across asset tiers."
    )

    category_filter = st.multiselect(
        "Filter Asset Categories",
        options=list(ASSET_GROUPS.keys()),
        default=list(ASSET_GROUPS.keys()),
    )

    master_rows = []
    with st.spinner("Running backtest across all researched assets..."):
        for group, ticker in ALL_ASSETS:
            if group not in category_filter:
                continue
            asset_df = load_or_fetch_data(
                ticker,
                period=period,
                interval="1d",
                force_refresh=force_refresh,
            )
            if asset_df.empty:
                continue

            res_df, _ = run_single_asset_backtest(
                asset_df,
                capital=initial_capital,
                trade_cost=trade_cost,
                fast_a=20,
                slow_a=50,
                fast_b=50,
                slow_b=200,
            )
            res_df.insert(0, "Ticker", ticker)
            res_df.insert(0, "Category", group)
            master_rows.append(res_df)

    if master_rows:
        master_df = pd.concat(master_rows, ignore_index=True)

        # Summary Highlights
        best_per_ticker = master_df.loc[
            master_df.groupby("Ticker")["Return (%)"].idxmax()
        ]
        win_counts = best_per_ticker["Strategy"].value_counts()

        m1, m2, m3 = st.columns(3)
        m1.metric("Buy & Hold Wins", f"{win_counts.get('Buy & Hold', 0)} / {len(best_per_ticker)} assets")
        m2.metric("50/200 DMA Wins", f"{win_counts.get('50/200 DMA', 0)} / {len(best_per_ticker)} assets")
        m3.metric("20/50 DMA Wins", f"{win_counts.get('20/50 DMA', 0)} / {len(best_per_ticker)} assets")

        # Grouped Bar Chart of Returns
        st.markdown("### Return (%) Comparison Across All Selected Assets")
        fig_bar = go.Figure()
        for strat, color in [
            ("Buy & Hold", "#1f77b4"),
            ("20/50 DMA", "#ff7f0e"),
            ("50/200 DMA", "#2ca02c"),
        ]:
            sub = master_df[master_df["Strategy"] == strat]
            fig_bar.add_trace(
                go.Bar(
                    x=sub["Ticker"],
                    y=sub["Return (%)"],
                    name=strat,
                    marker_color=color,
                )
            )
        fig_bar.update_layout(
            barmode="group",
            height=430,
            xaxis_title="Asset Ticker",
            yaxis_title="Total Return (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # Master Table + CSV Download
        st.markdown("### Complete Backtest Table")
        st.dataframe(master_df, use_container_width=True, hide_index=True)

        csv_bytes = master_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Full Results as CSV",
            data=csv_bytes,
            file_name=f"master_dma_backtest_{period}.csv",
            mime="text/csv",
        )


# ==========================================
# TAB 3: RESEARCH SYNTHESIS & THEORY
# ==========================================
with tab3:
    st.subheader("Research Synthesis & Key Findings")

    st.markdown(
        """
        ### 1. Core Thesis: Risk Management vs. Return Boosting
        Across **11 Indian equities and commodity ETFs**, moving-average crossover rules act as **conditional crash-protection filters** rather than universal return boosters:
        - **Steady Compounding Regimes (`TITAN`, `HDFCBANK`, `PERSISTENT`, `POLYCAB`, `RITES`, `IDBI`, `GOLDBEES`):**
          **Buy & Hold** outperforms because moving averages inherently lag price reversals, causing late entries and premature exits during temporary dips.
        - **Severe Crash / Boom-and-Bust Regimes (`TCS`, `TRENT`, `SONACOMS`, `SILVERBEES`):**
          **50/200 DMA** steps into cash (`0.0` exposure) after trend breakdowns, preserving accumulated gains and cutting maximum peak-to-trough drawdowns.

        ---

        ### 2. Why 50/200 DMA Outperforms 20/50 DMA
        - **Trade Discipline:** `50/200 DMA` executes only **3 to 7 trades** over 5 years, whereas `20/50 DMA` triggers **21 to 35 trades**.
        - **Friction & Whipsaw Drag:** With realistic `0.10%` per-trade friction, fast crossovers suffer repeated false signals during sideways or choppy markets—especially in volatile **Small-Cap** stocks.

        ---

        ### 3. Behavior Across Asset Tiers
        | Asset Tier | Tickers Tested | Characteristic Price Behavior | Impact on DMA Strategy |
        | :--- | :--- | :--- | :--- |
        | **Large-Cap** | `TITAN.NS`, `HDFCBANK.NS`, `TCS.NS` | Institutional liquidity, smoother trends | Low trade count; protects against slow bear trends (`TCS`) but lags steady growers (`TITAN`). |
        | **Mid-Cap** | `TRENT.NS`, `PERSISTENT.NS`, `POLYCAB.NS` | High growth velocity + sharp tail crashes | High opportunity cost on steady climbers (`PERSISTENT`), major drawdown shield on boom-bust (`TRENT` `-73.3%` DD). |
        | **Small-Cap** | `RITES.NS`, `SONACOMS.NS`, `IDBI.NS` | High volatility, wide swings (`-47%` to `-53%` DD) | Fast `20/50` gets whipsawed heavily; `50/200` filters noise and excels during prolonged slumps (`SONACOMS`). |
        | **Commodities** | `GOLDBEES.NS`, `SILVERBEES.NS` | Macro/supply-demand driven; Silver far more volatile than Gold | `GOLDBEES` tracks Buy & Hold closely with lower DD; `SILVERBEES` sees a `+53.4%` edge from `50/200 DMA` crash avoidance. |
        """
    )