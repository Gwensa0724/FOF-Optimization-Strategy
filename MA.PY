import numpy as np
import pandas as pd
import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import akshare as ak
from montikalo import START_DATE, END_DATE, FUND_CODES


OUTPUT_DIR = Path('reports')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PORTFOLIO_SUMMARY_PATH = OUTPUT_DIR / 'optimal_portfolio_summary.csv'
DEFAULT_PROFILES = ['Max Sharpe', 'Min Volatility', 'Max Sortino', 'Max Calmar']
DEFAULT_STRATEGIES = ['sma_crossover', 'ema_crossover', 'rsi_reversion', 'macd_cross']


def fetch_fund_data(code='000001', start_date=None, end_date=None):
    """通过 akshare 拉取基金/ETF 的净值数据，并整理成统一的日期和收盘价列。"""
    if start_date is None:
        start_date = START_DATE
    if end_date is None:
        end_date = END_DATE

    start = start_date.replace('-', '') if isinstance(start_date, str) else start_date.strftime('%Y%m%d')
    end = end_date.replace('-', '') if isinstance(end_date, str) else end_date.strftime('%Y%m%d')

    raw = pd.DataFrame()
    try:
        raw = ak.fund_open_fund_info_em(symbol=code, indicator='单位净值走势', period='成立来')
    except Exception:
        raw = pd.DataFrame()

    if raw is None or raw.empty or '净值日期' not in raw.columns:
        try:
            raw = ak.fund_etf_hist_em(symbol=code, period='daily', start_date=start, end_date=end, adjust='')
        except Exception:
            raw = pd.DataFrame()

    if raw is None or raw.empty or '净值日期' not in raw.columns:
        try:
            raw = ak.fund_lof_hist_em(symbol=code, period='daily', start_date=start, end_date=end, adjust='')
        except Exception as e:
            raise RuntimeError(f'无法获取基金数据 {code}: {e}') from e

    if raw is None or raw.empty or '净值日期' not in raw.columns:
        raise RuntimeError(f'无法获取基金数据 {code}')

    raw['净值日期'] = pd.to_datetime(raw['净值日期'])
    raw = raw.loc[(raw['净值日期'] >= pd.to_datetime(start_date)) & (raw['净值日期'] <= pd.to_datetime(end_date))]
    raw = raw.sort_values('净值日期').drop_duplicates(subset='净值日期', keep='last')

    df = raw.rename(columns={'净值日期': 'date', '单位净值': 'close'})[['date', 'close']].copy()
    df = df.sort_values('date').reset_index(drop=True)
    return df


def load_profile_weights(csv_path=PORTFOLIO_SUMMARY_PATH, profile_name='Max Sharpe'):
    """从 montikalo 生成的 CSV 中读取某一种组合配置的权重。"""
    if not csv_path.exists():
        raise FileNotFoundError(f'未找到组合权重文件: {csv_path}')

    summary_df = pd.read_csv(csv_path)
    if 'Strategy' not in summary_df.columns:
        raise ValueError('组合权重文件缺少 Strategy 列')

    row = summary_df.loc[summary_df['Strategy'] == profile_name]
    if row.empty:
        raise ValueError(f'组合权重文件中未找到策略 {profile_name}')

    weight_cols = [col for col in summary_df.columns if col.startswith('Weight_')]
    if not weight_cols:
        raise ValueError('组合权重文件中没有权重列')

    weights = row.iloc[0][weight_cols].astype(float).values
    weights = weights / weights.sum()
    codes = [col.replace('Weight_', '') for col in weight_cols]
    return pd.Series(weights, index=codes), codes


def calc_moving_average(df, window, price_col='close', new_col=None):
    """计算简单移动均线。"""
    if new_col is None:
        new_col = f'{window}d_ma'
    df[new_col] = df[price_col].rolling(window=window, min_periods=window).mean()
    return df


def calc_ema(df, window, price_col='close', new_col=None):
    """计算指数移动均线。"""
    if new_col is None:
        new_col = f'{window}d_ema'
    df[new_col] = df[price_col].ewm(span=window, adjust=False).mean()
    return df


def calc_rsi(df, window=14, price_col='close', new_col='rsi'):
    """计算相对强弱指标 RSI。"""
    close = df[price_col].astype(float)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    df[new_col] = rsi
    return df


def calc_macd(df, fast=12, slow=26, signal=9, price_col='close'):
    """计算 MACD 指标。"""
    ema_fast = df[price_col].ewm(span=fast, adjust=False).mean()
    ema_slow = df[price_col].ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    df['macd'] = macd
    df['macd_signal'] = signal_line
    return df


def build_position_series(df, strategy_name):
    """根据四种不同指标生成交易信号。"""
    position = np.zeros(len(df), dtype=float)

    if strategy_name == 'sma_crossover':
        position[20:] = np.where(df['short_ma'].iloc[20:] > df['long_ma'].iloc[20:], 1.0, 0.0)
    elif strategy_name == 'ema_crossover':
        position[20:] = np.where(df['ema_fast'].iloc[20:] > df['ema_slow'].iloc[20:], 1.0, 0.0)
    elif strategy_name == 'rsi_reversion':
        prev_position = 0.0
        for i in range(1, len(df)):
            rsi = df['rsi'].iloc[i]
            if pd.notna(rsi):
                if rsi < 30:
                    prev_position = 1.0
                elif rsi > 70:
                    prev_position = 0.0
                position[i] = prev_position
    elif strategy_name == 'macd_cross':
        position[1:] = np.where(df['macd'].iloc[1:] > df['macd_signal'].iloc[1:], 1.0, 0.0)
    else:
        raise ValueError(f'未知策略: {strategy_name}')

    return position


def evaluate_strategy(portfolio_returns, strategy_name, position):
    """用组合收益来评估某个指标策略在某个组合权重配置下的回测结果。"""
    position = pd.Series(position, index=portfolio_returns.index)
    signal_position = position.shift(1).fillna(0.0)
    strategy_return = portfolio_returns * signal_position
    nav = (1.0 + strategy_return).cumprod()
    peak = nav.cummax()
    drawdown = nav / peak - 1.0

    return {
        'strategy': strategy_name,
        'position': signal_position,
        'strategy_return': strategy_return,
        'nav': nav,
        'max_drawdown': drawdown.min(),
        'final_value': nav.iloc[-1],
        'trade_count': int((signal_position.diff().abs() > 0).sum()),
    }


def run_multi_strategy_backtest(start_date=None, end_date=None, profile_names=None):
    """主流程：先用 montikalo 的四种组合权重配置，再对 10 只基金按四种指标策略逐个生成信号，最后按权重汇总组合收益。"""
    if start_date is None:
        start_date = START_DATE
    if end_date is None:
        end_date = END_DATE
    if profile_names is None:
        profile_names = DEFAULT_PROFILES

    all_results = []
    nav_by_profile = {}
    for profile_name in profile_names:
        weights, codes = load_profile_weights(profile_name=profile_name)

        # 对每个策略，分别把所有基金按权重汇总得到组合收益
        strategy_daily_returns = {strategy_name: pd.Series(dtype=float) for strategy_name in DEFAULT_STRATEGIES}
        base_daily_returns = pd.Series(dtype=float)

        for code, weight in zip(codes, weights):
            fund_df = fetch_fund_data(code=code, start_date=start_date, end_date=end_date)
            fund_df['date'] = pd.to_datetime(fund_df['date'])
            fund_df = fund_df.sort_values('date').set_index('date')

            fund_df = calc_moving_average(fund_df, 20, new_col='short_ma')
            fund_df = calc_moving_average(fund_df, 50, new_col='long_ma')
            fund_df = calc_ema(fund_df, 10, new_col='ema_fast')
            fund_df = calc_ema(fund_df, 30, new_col='ema_slow')
            fund_df = calc_rsi(fund_df, window=14)
            fund_df = calc_macd(fund_df)

            fund_returns = fund_df['close'].pct_change().fillna(0.0)
            base_daily_returns = base_daily_returns.add(fund_returns * weight, fill_value=0.0)

            for strategy_name in DEFAULT_STRATEGIES:
                position = build_position_series(fund_df, strategy_name)
                signal_position = pd.Series(position, index=fund_df.index).shift(1).fillna(0.0)
                strategy_return = fund_returns * signal_position
                strategy_daily_returns[strategy_name] = strategy_daily_returns[strategy_name].add(
                    strategy_return * weight,
                    fill_value=0.0,
                )

        nav_by_profile[profile_name] = {}
        base_nav = (1.0 + base_daily_returns.sort_index()).cumprod()
        nav_by_profile[profile_name]['base_hold'] = base_nav
        for strategy_name in DEFAULT_STRATEGIES:
            strategy_daily_returns[strategy_name] = strategy_daily_returns[strategy_name].sort_index()
            nav = (1.0 + strategy_daily_returns[strategy_name]).cumprod()
            drawdown = nav / nav.cummax() - 1.0
            nav_by_profile[profile_name][strategy_name] = nav
            all_results.append({
                'profile': profile_name,
                'strategy': strategy_name,
                'final_value': nav.iloc[-1],
                'total_return': nav.iloc[-1] - 1.0,
                'max_drawdown': drawdown.min(),
                'trade_count': int((strategy_daily_returns[strategy_name].abs() > 0).sum()),
                'weights': weights.to_dict(),
            })

    summary_df = pd.DataFrame(all_results)
    return {
        'summary': summary_df,
        'weights_by_profile': {p: load_profile_weights(profile_name=p)[0] for p in profile_names},
        'nav_by_profile': nav_by_profile,
    }


def plot_strategy_navs(result_bundle, profile_name='Max Sharpe'):
    """统一起点绘制指定 profile 上的策略 NAV 对比图。"""
    navs = result_bundle['nav_by_profile'].get(profile_name)
    if navs is None:
        raise ValueError(f'未找到 profile: {profile_name}')

    plot_df = pd.DataFrame({name: nav for name, nav in navs.items()})
    plot_df = plot_df.ffill().bfill()
    plot_df = plot_df / plot_df.iloc[0]

    plt.figure(figsize=(14, 7))
    for strategy_name in plot_df.columns:
        plt.plot(plot_df.index, plot_df[strategy_name], label=strategy_name)

    plt.title(f'Strategy NAV Comparison - {profile_name}')
    plt.xlabel('Date')
    plt.ylabel('Normalized NAV')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f'strategy_nav_comparison_{profile_name.replace(" ", "_")}.png', dpi=200)
    plt.close()


if __name__ == '__main__':
    result_bundle = run_multi_strategy_backtest(
        start_date=START_DATE,
        end_date=END_DATE,
        profile_names=DEFAULT_PROFILES,
    )
    print('组合权重配置：')
    for profile_name, weights in result_bundle['weights_by_profile'].items():
        print(f'[{profile_name}]')
        print(weights)
    print('\n回测汇总：')
    print(result_bundle['summary'].to_string(index=False))

    # 统一起点的 NAV 对比图，避免起点价值差异导致视觉误导
    for profile_name in DEFAULT_PROFILES:
        plot_strategy_navs(result_bundle, profile_name=profile_name)
    print(f'已保存图表到 {OUTPUT_DIR}')