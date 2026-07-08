# FOF Optimization and Timing Backtest

基于 Python 的 FOF 基金组合配置与择时回测项目。项目围绕候选基金池的历史净值，完成净值整理、收益风险指标计算、蒙特卡洛组合优化、组合层面择时回测和可视化报告输出。

## Project Objective

本项目模拟 FOF 项目实施中的一条分析链路：

1. 整理候选基金/ETF 历史净值数据。
2. 使用蒙特卡洛模拟生成大量资产配置方案。
3. 按最大 Sharpe、最小波动率、最大 Sortino、最大 Calmar 选出代表性组合。
4. 在组合权重基础上，对组合内各基金分别生成技术指标择时信号。
5. 汇总组合层面收益，比较买入持有与 SMA、EMA、RSI、MACD 择时策略的效果。

## Data and Universe

- 数据源：AKShare
- 时间区间：2015-01-01 至 2025-01-01
- 候选池：10 只基金/ETF，覆盖权益、债券、黄金、海外市场等资产方向
- 输出目录：`reports/`

核心候选代码见 `montikalo.py` 中的 `FUND_CODES`。

## Methodology

### 1. FOF Portfolio Optimization

`montikalo.py` 完成以下工作：

- 拉取基金/ETF 历史净值。
- 构建基金净值矩阵和日收益率矩阵。
- 随机生成 50,000 组组合权重。
- 计算年化收益、年化波动率、Sharpe Ratio、Sortino Ratio、Calmar Ratio、月度胜率和最大回撤持续时间。
- 输出四类代表性组合：
  - Max Sharpe
  - Min Volatility
  - Max Sortino
  - Max Calmar

### 2. Portfolio Timing Backtest

`MA.PY` 读取 `reports/optimal_portfolio_summary.csv` 中的组合权重，并在组合内逐基金生成择时信号：

- `sma_crossover`：20 日均线与 50 日均线交叉
- `ema_crossover`：10 日 EMA 与 30 日 EMA 交叉
- `rsi_reversion`：RSI 低位买入、高位卖出
- `macd_cross`：MACD 与信号线交叉

每只基金的策略收益按 FOF 权重汇总，得到组合层面的择时回测结果。

## Key Results

上游蒙特卡洛优化显示，最优组合相较随机组合平均水平有明显风险收益改善。50,000 组模拟组合中，平均 Sharpe Ratio 约为 0.42，最优 Sharpe Ratio 约为 0.75；平均 Calmar Ratio 约为 0.26，最优 Calmar Ratio 约为 0.67。

下游择时回测显示，MACD 择时是四类技术指标中最稳定的风险控制方案。以 Max Sharpe 组合为例：

- 买入持有最终净值约为 2.348，总收益约 134.8%，最大回撤约 -19.2%。
- MACD 择时最终净值约为 2.294，总收益约 129.4%，最大回撤约 -9.0%。

因此，该策略框架的主要价值不是显著提高最终收益，而是在保留主要收益的同时明显降低组合回撤。

## Outputs

主要输出文件包括：

- `reports/optimal_portfolio_summary.csv`：四类最优组合的收益风险指标和权重。
- `reports/efficient_frontier.png`：蒙特卡洛模拟有效前沿。
- `reports/optimal_portfolios_nav_comparison.png`：四类最优组合净值对比。
- `reports/optimal_portfolios_drawdown_comparison.png`：四类最优组合回撤对比。
- `reports/strategy_nav_comparison_Max_Sharpe.png`：Max Sharpe 组合择时策略对比。
- `reports/strategy_nav_comparison_Min_Volatility.png`：Min Volatility 组合择时策略对比。
- `reports/strategy_nav_comparison_Max_Sortino.png`：Max Sortino 组合择时策略对比。
- `reports/strategy_nav_comparison_Max_Calmar.png`：Max Calmar 组合择时策略对比。

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python montikalo.py
python MA.PY
```

`montikalo.py` 会生成组合优化结果，`MA.PY` 会基于组合权重生成择时回测图表。

## Notes

- 本项目为历史回测研究，不构成投资建议。
- `portfolio_simulation_results.csv` 体积较大，已从 Git 跟踪中排除，可通过重新运行 `montikalo.py` 复现。
- AKShare 接口可能受网络和数据源稳定性影响。
