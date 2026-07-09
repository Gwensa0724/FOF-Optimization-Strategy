
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import akshare as ak
import concurrent.futures

# --- Configuration ---
FUND_CODES = ['000001', '110011', '519674', '161039', '159915', '502000', '511010', '161226', '513100', '518880']
FUND_NAMES = {
    '000001': '华夏成长混合',
    '110011': '易方达消费行业',
    '519674': '中欧医疗健康',
    '161039': '南方中证500ETF',
    '159915': '鹏华中证500ETF',
    '502000': '嘉实沪深300ETF',
    '511010': '国泰上证5年期国债ETF',
    '161226': '国投瑞银白银期货 (LOF)',
    '513100': '国泰纳斯达克 100ETF',
    '518880': '华安黄金 ETF'
}
START_DATE = '2015-01-01'
END_DATE = '2025-01-01'
RISK_FREE_RATE = 0.02
NUM_PORTFOLIOS = 50000
OUTPUT_DIR = Path('reports')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Helper Functions for Ratio Calculation ---

def fetch_fund_net_value(code, start_date, end_date, timeout_seconds=15):
    raw = pd.DataFrame()
    start = start_date.replace('-', '')
    end = end_date.replace('-', '')

    def try_fetch(fetch_fn, *args, **kwargs):
        try:
            return fetch_fn(*args, **kwargs)
        except Exception:
            return pd.DataFrame()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(try_fetch, ak.fund_open_fund_info_em, code, '单位净值走势', '成立来')
        try:
            raw = future.result(timeout=timeout_seconds)
        except concurrent.futures.TimeoutError:
            raw = pd.DataFrame()

    if raw is None or raw.empty or '净值日期' not in raw.columns:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(try_fetch, ak.fund_etf_hist_em, code, 'daily', start, end, '')
            try:
                raw = future.result(timeout=timeout_seconds)
            except concurrent.futures.TimeoutError:
                raw = pd.DataFrame()

    if raw is None or raw.empty or '净值日期' not in raw.columns:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(try_fetch, ak.fund_lof_hist_em, code, 'daily', start, end, '')
            try:
                raw = future.result(timeout=timeout_seconds)
            except concurrent.futures.TimeoutError as e:
                print(f"Timeout while fetching NAV for {code}: {e}")
                raw = pd.DataFrame()

    if raw is None or raw.empty:
        print(f"No NAV history returned for {code}.")
        return pd.Series(dtype=float)

    if '净值日期' in raw.columns and '单位净值' in raw.columns:
        date_col = '净值日期'
        nav_col = '单位净值'
    elif raw.shape[1] >= 2:
        date_col = raw.columns[0]
        nav_col = raw.columns[1]
    else:
        print(f"NAV data format unexpected for {code}. Columns: {list(raw.columns)}")
        return pd.Series(dtype=float)

    raw[date_col] = pd.to_datetime(raw[date_col], errors='coerce')
    raw[nav_col] = pd.to_numeric(raw[nav_col], errors='coerce')
    raw = raw.dropna(subset=[date_col, nav_col])
    raw = raw.loc[(raw[date_col] >= pd.to_datetime(start_date)) & (raw[date_col] <= pd.to_datetime(end_date))]
    raw = raw.sort_values(date_col).drop_duplicates(subset=date_col, keep='last')

    nav_series = raw.set_index(date_col)[nav_col].astype(float).rename(code)
    return nav_series


def build_fund_universe(codes, start_date, end_date):
    series_list = []
    for code in codes:
        series = fetch_fund_net_value(code, start_date, end_date)
        if series.empty:
            continue
        series_list.append(series)

    if not series_list:
        return pd.DataFrame()

    data = pd.concat(series_list, axis=1).sort_index().ffill().dropna()
    return data


def calculate_sortino_ratio(returns, weights, risk_free_rate, annualization_factor):
    portfolio_returns = (returns * weights).sum(axis=1)
    MAR = 0.0
    downside_returns = portfolio_returns[portfolio_returns < MAR]

    if downside_returns.empty:
        return np.nan

    downside_deviation = np.sqrt(np.mean(downside_returns**2)) * np.sqrt(annualization_factor)
    annual_return = portfolio_returns.mean() * annualization_factor
    return (annual_return - risk_free_rate) / downside_deviation


def calculate_calmar_ratio(returns, weights, annualization_factor):
    portfolio_returns = (returns * weights).sum(axis=1)
    cumulative_returns = (1 + portfolio_returns).cumprod()
    peak = cumulative_returns.expanding(min_periods=1).max()
    drawdown = cumulative_returns / peak - 1.0
    max_drawdown = -drawdown.min()
    annual_return = portfolio_returns.mean() * annualization_factor
    if max_drawdown == 0:
        return np.nan
    return annual_return / max_drawdown


def calculate_monthly_win_rate(portfolio_nav):
    monthly_return = portfolio_nav.resample('ME').last().pct_change()
    if monthly_return.empty:
        return np.nan
    return (monthly_return > 0).mean()


def calculate_max_drawdown_duration(portfolio_nav):
    cumulative = portfolio_nav / portfolio_nav.iloc[0]
    peak = cumulative.cummax()
    underwater = cumulative < peak
    max_duration = 0
    current_duration = 0
    for is_under in underwater:
        if is_under:
            current_duration += 1
            max_duration = max(max_duration, current_duration)
        else:
            current_duration = 0
    return max_duration


def build_portfolio_nav(returns, weights):
    portfolio_returns = (returns * weights).sum(axis=1)
    return (1 + portfolio_returns).cumprod()


def portfolio_optimizer(fund_codes, risk_free_rate, num_portfolios):
    data = build_fund_universe(fund_codes, START_DATE, END_DATE)
    if data.empty:
        print('Failed to build fund universe. Please check fund codes and AKShare connection.')
        return None, None, None, None

    actual_fund_codes = list(data.columns)
    if not actual_fund_codes:
        print('No valid fund data could be loaded.')
        return None, None, None, None

    missing_codes = [code for code in fund_codes if code not in actual_fund_codes]
    if missing_codes:
        print(f'Warning: the following fund codes were skipped because their NAV data could not be loaded: {missing_codes}')

    returns = data.pct_change().dropna()
    annualization_factor = 252
    mean_daily_returns = returns.mean()
    cov_matrix = returns.cov() * annualization_factor

    portfolio_results = np.zeros((num_portfolios, len(actual_fund_codes) + 5))
    for i in range(num_portfolios):
        weights = np.random.random(len(actual_fund_codes))
        weights /= weights.sum()

        portfolio_return = np.sum(mean_daily_returns * weights) * annualization_factor
        portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility
        sortino_ratio = calculate_sortino_ratio(returns, weights, risk_free_rate, annualization_factor)
        calmar_ratio = calculate_calmar_ratio(returns, weights, annualization_factor)

        portfolio_results[i, 0] = portfolio_return
        portfolio_results[i, 1] = portfolio_volatility
        portfolio_results[i, 2] = sharpe_ratio
        portfolio_results[i, 3] = sortino_ratio
        portfolio_results[i, 4] = calmar_ratio
        portfolio_results[i, 5:] = weights

    column_names = ['Return', 'Volatility', 'Sharpe_Ratio', 'Sortino_Ratio', 'Calmar_Ratio'] + [f'Weight_{code}' for code in actual_fund_codes]
    results_df = pd.DataFrame(portfolio_results, columns=column_names)

    best_indices = {
        'Max Sharpe': results_df['Sharpe_Ratio'].idxmax(),
        'Min Volatility': results_df['Volatility'].idxmin(),
        'Max Sortino': results_df['Sortino_Ratio'].idxmax(),
        'Max Calmar': results_df['Calmar_Ratio'].idxmax(),
    }

    optimal_portfolios = {}
    for label, idx in best_indices.items():
        row = results_df.iloc[idx]
        weights = row[[f'Weight_{code}' for code in actual_fund_codes]].values
        nav = build_portfolio_nav(returns, weights)
        optimal_portfolios[label] = {
            'metrics': row,
            'weights': weights,
            'nav': nav,
            'monthly_win_rate': calculate_monthly_win_rate(nav),
            'max_drawdown_duration': calculate_max_drawdown_duration(nav),
        }

    return results_df, optimal_portfolios, returns, actual_fund_codes


def format_portfolio_display(label, portfolio, fund_codes):
    metrics = portfolio['metrics']
    print(f"\n--- {label} ---")
    print(f"Annual Return:            {metrics['Return']:.2%}")
    print(f"Annual Volatility:        {metrics['Volatility']:.2%}")
    print(f"Sharpe Ratio:             {metrics['Sharpe_Ratio']:.4f}")
    print(f"Sortino Ratio:            {metrics['Sortino_Ratio']:.4f}")
    print(f"Calmar Ratio:             {metrics['Calmar_Ratio']:.4f}")
    print(f"Monthly Win Rate:         {portfolio['monthly_win_rate']:.2%}")
    print(f"Max Drawdown Duration:    {portfolio['max_drawdown_duration']} days")
    print('Allocation Weights:')
    weight_map = {FUND_NAMES.get(code, code): w for code, w in zip(fund_codes, portfolio['weights'])}
    for name, weight in sorted(weight_map.items(), key=lambda item: item[1], reverse=True):
        print(f"  {name:<18}: {weight:.2%}")


def save_report_files(results_df, optimal_portfolios, fund_codes):
    results_file = OUTPUT_DIR / 'portfolio_simulation_results.csv'
    results_df.to_csv(results_file, index=False)
    print(f'Saved portfolio performance table to {results_file}')

    summary_rows = []
    for label, portfolio in optimal_portfolios.items():
        row = portfolio['metrics']
        summary = {
            'Strategy': label,
            'Return': row['Return'],
            'Volatility': row['Volatility'],
            'Sharpe_Ratio': row['Sharpe_Ratio'],
            'Sortino_Ratio': row['Sortino_Ratio'],
            'Calmar_Ratio': row['Calmar_Ratio'],
            'Monthly_Win_Rate': portfolio['monthly_win_rate'],
            'Max_Drawdown_Duration': portfolio['max_drawdown_duration'],
        }
        for code, w in zip(fund_codes, portfolio['weights']):
            summary[f'Weight_{code}'] = w
        summary_rows.append(summary)

    summary_df = pd.DataFrame(summary_rows)
    summary_file = OUTPUT_DIR / 'optimal_portfolio_summary.csv'
    summary_df.to_csv(summary_file, index=False)
    print(f'Saved optimal portfolio summary to {summary_file}')

    frontier_path = OUTPUT_DIR / 'efficient_frontier.png'
    plot_efficient_frontier(results_df, optimal_portfolios, frontier_path)
    print(f'Saved efficient frontier plot to {frontier_path}')

    for label, portfolio in optimal_portfolios.items():
        nav_path = OUTPUT_DIR / f"{label.replace(' ', '_').lower()}_nav_curve.png"
        plot_nav_curve(portfolio['nav'], f"{label} NAV Curve", nav_path)

        drawdown_path = OUTPUT_DIR / f"{label.replace(' ', '_').lower()}_drawdown_curve.png"
        plot_drawdown_curve(portfolio['nav'], f"{label} Drawdown Curve", drawdown_path)

        weights_path = OUTPUT_DIR / f"{label.replace(' ', '_').lower()}_weights.png"
        plot_weights_pie(portfolio['weights'], fund_codes, f"{label} Allocation", weights_path)

    print(f'Saved individual strategy NAV, drawdown, and weight pie charts to {OUTPUT_DIR}')

    comparison_nav_path = OUTPUT_DIR / 'optimal_portfolios_nav_comparison.png'
    plot_all_nav_comparison(optimal_portfolios, comparison_nav_path)

    comparison_drawdown_path = OUTPUT_DIR / 'optimal_portfolios_drawdown_comparison.png'
    plot_all_drawdown_comparison(optimal_portfolios, comparison_drawdown_path)

    comparison_weights_path = OUTPUT_DIR / 'optimal_portfolios_weights_bar.png'
    plot_weights_bar(optimal_portfolios, fund_codes, comparison_weights_path)

    print(f'Saved comparison charts for all strategies to {OUTPUT_DIR}')


def plot_efficient_frontier(results_df, optimal_portfolios, output_path):
    plt.figure(figsize=(12, 7))
    scatter = plt.scatter(
        results_df['Volatility'],
        results_df['Return'],
        c=results_df['Sharpe_Ratio'],
        cmap='viridis',
        s=10,
        alpha=0.7,
    )
    plt.colorbar(scatter, label='Sharpe Ratio')
    markers = [
        ('Max Sharpe', 'red', '*'),
        ('Min Volatility', 'blue', 'D'),
        ('Max Sortino', 'magenta', '^'),
        ('Max Calmar', 'cyan', 'v'),
    ]
    for label, color, marker in markers:
        portfolio = optimal_portfolios[label]['metrics']
        plt.scatter(
            portfolio['Volatility'],
            portfolio['Return'],
            color=color,
            marker=marker,
            s=120,
            edgecolor='black',
            label=label,
        )
    plt.title('Efficient Frontier - FOF Candidate Portfolio Simulation')
    plt.xlabel('Annualized Volatility')
    plt.ylabel('Annualized Return')
    plt.legend(loc='best')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_nav_curve(nav, title, output_path):
    plt.figure(figsize=(12, 7))
    plt.plot(nav.index, nav.values, color='darkgreen')
    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel('Portfolio NAV')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_drawdown_curve(nav, title, output_path):
    cumulative = nav / nav.iloc[0]
    peak = cumulative.cummax()
    drawdown = cumulative / peak - 1
    plt.figure(figsize=(12, 7))
    plt.fill_between(drawdown.index, drawdown.values, color='orangered')
    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel('Drawdown')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_weights_pie(weights, fund_codes, title, output_path):
    labels = [FUND_NAMES.get(code, code) for code in fund_codes]
    plt.figure(figsize=(10, 10))
    plt.pie(weights, labels=labels, autopct='%1.1f%%', startangle=140)
    plt.title(title)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_all_nav_comparison(optimal_portfolios, output_path):
    plt.figure(figsize=(14, 8))
    for label, portfolio in optimal_portfolios.items():
        plt.plot(portfolio['nav'].index, portfolio['nav'].values, label=label)
    plt.title('NAV Comparison of Optimal Portfolios')
    plt.xlabel('Date')
    plt.ylabel('Portfolio NAV')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_all_drawdown_comparison(optimal_portfolios, output_path):
    plt.figure(figsize=(14, 8))
    for label, portfolio in optimal_portfolios.items():
        nav = portfolio['nav']
        cumulative = nav / nav.iloc[0]
        peak = cumulative.cummax()
        drawdown = cumulative / peak - 1
        plt.plot(drawdown.index, drawdown.values, label=label)
    plt.title('Drawdown Comparison of Optimal Portfolios')
    plt.xlabel('Date')
    plt.ylabel('Drawdown')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_weights_bar(optimal_portfolios, fund_codes, output_path):
    labels = [FUND_NAMES.get(code, code) for code in fund_codes]
    x = np.arange(len(labels))
    width = 0.2
    plt.figure(figsize=(14, 8))

    for idx, (label, portfolio) in enumerate(optimal_portfolios.items()):
        weights = portfolio['weights']
        plt.bar(x + idx * width, weights, width, label=label)

    plt.xticks(x + width * (len(optimal_portfolios) - 1) / 2, labels, rotation=45, ha='right')
    plt.title('Weight Comparison Across Optimal Portfolios')
    plt.ylabel('Allocation Weight')
    plt.legend()
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    print('Building fund universe and running FOF portfolio simulation...')
    results, optimal_ports, returns, actual_fund_codes = portfolio_optimizer(
        fund_codes=FUND_CODES,
        risk_free_rate=RISK_FREE_RATE,
        num_portfolios=NUM_PORTFOLIOS,
    )

    if results is None:
        raise SystemExit('Portfolio optimizer failed. Please verify fund codes and network access for AKShare.')

    print(f'Portfolio simulation completed using {len(actual_fund_codes)} funds ({len(FUND_CODES) - len(actual_fund_codes)} skipped if any).')
    for label, portfolio in optimal_ports.items():
        format_portfolio_display(label, portfolio, actual_fund_codes)

    save_report_files(results, optimal_ports, actual_fund_codes)

    print('Report generation complete. Files are saved under the reports/ folder.')
