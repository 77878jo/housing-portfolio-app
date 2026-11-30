"""
Calculations for the housing & construction portfolio app.

This file does all the maths; app.py only draws the page. Every formula follows the
notebook (FM_Assigment.ipynb), using the same variable names where possible, so that
with the notebook's settings (all 18 stocks, rebalanced to equal weights every month,
0.5% transaction cost, February 2011 to December 2025) the app gives the same numbers
as the notebook and the prospectus.

Conventions, as in the notebook:
- Returns are monthly, in EUR, including dividends (Yahoo Finance adjusted prices).
- Annualized return = mean monthly return x 12.
  Annualized volatility = monthly standard deviation x sqrt(12).
- Risk-free rate = ECB 3-month AAA euro area government yield, converted to a monthly
  return and lagged one month. The notebook does this; the app reads the result.
- Sharpe ratio = annualized mean excess return / annualized volatility of excess returns.
- Alpha and beta come from regressing the portfolio's monthly excess return on the
  benchmark's monthly excess return (beta = cov / var). Alpha is annualized (x 12);
  beta is not annualized.
- Information ratio = annualized mean of (portfolio - benchmark) divided by the
  annualized standard deviation of (portfolio - benchmark).
- Transaction costs: in each month the portfolio is rebalanced, cost x turnover is
  deducted from that month's return. Turnover = sum over stocks of
  |weight before rebalancing - target weight|, which counts buys plus sells (two-way).
  The first purchase is not charged.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings shared with the notebook
# ---------------------------------------------------------------------------

DATA_FILE = "portfolio_data.csv"        # written by the export cell at the end of the notebook
SAMPLE_DATA_FILE = "sample_data.csv"    # made-up test data, only used until portfolio_data.csv is uploaded

BENCHMARKS = {"EXV8.DE": "Construction & Materials ETF",
              "EXSA.DE": "STOXX Europe 600"}
BENCHMARK_SHORT_NAMES = {"EXV8.DE": "C&M ETF",          # as in the notebook's table labels
                         "EXSA.DE": "STOXX 600"}
RISK_FREE_COLUMN = "RF"

COMPANIES = {                            # ticker: (company, country)
    "BTRW.L": ("Barratt Redrow", "United Kingdom"),
    "PSN.L": ("Persimmon", "United Kingdom"),
    "TW.L": ("Taylor Wimpey", "United Kingdom"),
    "BKG.L": ("Berkeley Group", "United Kingdom"),
    "BWY.L": ("Bellway", "United Kingdom"),
    "HWDN.L": ("Howden Joinery", "United Kingdom"),
    "JM.ST": ("JM", "Sweden"),
    "NIBE-B.ST": ("NIBE Industrier", "Sweden"),
    "ASSA-B.ST": ("Assa Abloy", "Sweden"),
    "SGO.PA": ("Saint-Gobain", "France"),
    "HEI.DE": ("Heidelberg Materials", "Germany"),
    "HOLN.SW": ("Holcim", "Switzerland"),
    "SIKA.SW": ("Sika", "Switzerland"),
    "GEBN.SW": ("Geberit", "Switzerland"),
    "BZU.MI": ("Buzzi", "Italy"),
    "WIE.VI": ("Wienerberger", "Austria"),
    "KRX.IR": ("Kingspan", "Ireland"),
    "ROCK-B.CO": ("Rockwool", "Denmark"),
}

TRANSACTION_COST = 0.005                # notebook: transaction_cost = 0.005
REBALANCING_OPTIONS = {                 # months between rebalancings; None = never rebalance
    "Monthly": 1,
    "Quarterly": 3,
    "Every six months": 6,
    "Annually": 12,
    "Never (buy and hold)": None,
}
NOTEBOOK_REBALANCING = "Monthly"
ROLLING_WINDOW = 60                     # notebook: window = 60
COST_LEVELS = [0, 0.0025, 0.005, 0.01, 0.02]          # notebook: cost_levels
BREAKEVEN_GRID = np.arange(0, 0.20, 0.0005)           # notebook: np.arange(0, 0.20, 0.0005)
MIN_MONTHS = 24                         # shortest sample period the app accepts


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(path):
    """Read the data file written by the notebook's export cell and check it.

    Returns monthly_returns (one column per stock), benchmark_returns (one column per
    benchmark) and risk_free_monthly, all on the same month-end dates.
    Raises ValueError with a readable message if the file is not what the app expects.
    """
    file_name = Path(path).name
    # round_trip reads every number back exactly as the notebook wrote it
    data = pd.read_csv(path, float_precision="round_trip")

    if "Date" not in data.columns:
        raise ValueError(f"{file_name} has no 'Date' column. Use the file written by the notebook's export cell.")
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.set_index("Date")

    required = list(BENCHMARKS) + [RISK_FREE_COLUMN]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"{file_name} is missing these columns: {', '.join(missing)}.")

    stock_columns = [column for column in data.columns if column not in required]
    if not stock_columns:
        raise ValueError(f"{file_name} has no stock columns.")

    non_numeric = [column for column in data.columns if not pd.api.types.is_numeric_dtype(data[column])]
    if non_numeric:
        raise ValueError(f"{file_name} has non-numeric values in: {', '.join(non_numeric)}.")

    columns_with_gaps = list(data.columns[data.isna().any()])
    if columns_with_gaps:
        raise ValueError(f"{file_name} has missing values in: {', '.join(columns_with_gaps)}.")

    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError(f"{file_name}: the dates must be unique and in increasing order.")

    months = data.index.to_period("M")
    if not (data.index == data.index + pd.offsets.MonthEnd(0)).all() or \
            len(pd.period_range(months[0], months[-1], freq="M")) != len(months):
        raise ValueError(f"{file_name}: expected consecutive month-end dates.")

    if (data[stock_columns + list(BENCHMARKS)] <= -1).any().any():
        raise ValueError(f"{file_name} contains a monthly return of -100% or less, which is not possible.")

    if len(data) < MIN_MONTHS:
        raise ValueError(f"{file_name} has only {len(data)} months; the app needs at least {MIN_MONTHS}.")

    monthly_returns = data[stock_columns]
    benchmark_returns = data[list(BENCHMARKS)]
    risk_free_monthly = data[RISK_FREE_COLUMN]
    return monthly_returns, benchmark_returns, risk_free_monthly


def month_labels(index):
    """Month labels such as '2011-02' for a month-end date index."""
    return list(index.strftime("%Y-%m"))


def format_month(label):
    """'2011-02' -> 'Feb 2011'."""
    return pd.Timestamp(f"{label}-01").strftime("%b %Y")


def select_period(data, start_label, end_label):
    """Rows of a DataFrame or Series from month start_label to month end_label, both included."""
    labels = data.index.strftime("%Y-%m")
    return data.loc[(labels >= start_label) & (labels <= end_label)]


def company_label(ticker):
    """'Persimmon (PSN.L)'; falls back to the ticker for stocks not in COMPANIES."""
    if ticker in COMPANIES:
        return f"{COMPANIES[ticker][0]} ({ticker})"
    return ticker


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------

@dataclass
class StrategyResult:
    weights_series: pd.Series                   # target weights, 1/n each
    start_weights: pd.DataFrame                 # weights held at the start of each month
    weighted_monthly_returns: pd.DataFrame      # weight x return, per stock and month
    portfolio_monthly_returns_gross: pd.Series  # before transaction costs
    monthly_turnover: pd.Series                 # two-way turnover; zero in months without rebalancing
    portfolio_monthly_returns: pd.Series        # after transaction costs
    rebalance: pd.Series                        # True in months that end with a rebalancing


def rebalancing_months(dates, rebalancing):
    """True for the month-ends at which the portfolio goes back to equal weights.

    Rebalancing follows the calendar: every month-end, every quarter-end (March, June,
    September, December), every June and December, every December, or never.
    """
    months_between = REBALANCING_OPTIONS[rebalancing]
    if months_between is None:
        return pd.Series(False, index=dates)
    return pd.Series(dates.month % months_between == 0, index=dates)


def start_of_month_weights(monthly_returns, weights_series, rebalance):
    """Weights held at the start of each month.

    The portfolio starts at the target weights. During a month each weight drifts with
    the stock's return relative to the portfolio's. At a rebalancing month-end the
    weights go back to target; otherwise the drifted weights carry into the next month.
    """
    weights_rows = []
    current_weights = weights_series
    for date, returns in monthly_returns.iterrows():
        weights_rows.append(current_weights.to_numpy())
        portfolio_return = (current_weights * returns).sum()
        drifted_weights = current_weights * (1 + returns) / (1 + portfolio_return)
        current_weights = weights_series if rebalance.loc[date] else drifted_weights
    return pd.DataFrame(weights_rows, index=monthly_returns.index, columns=weights_series.index)


def run_strategy(monthly_returns, stocks, rebalancing=NOTEBOOK_REBALANCING, transaction_cost=TRANSACTION_COST):
    """Equal-weighted portfolio of the chosen stocks, as in the notebook.

    With rebalancing="Monthly" this is exactly the notebook's calculation: the start-of-month
    weights are always 1/n, so the drifted weights and turnover are computed the same way.
    """
    unknown = [ticker for ticker in stocks if ticker not in monthly_returns.columns]
    if unknown:
        raise ValueError(f"Unknown stocks: {', '.join(unknown)}.")
    selected = [ticker for ticker in monthly_returns.columns if ticker in stocks]   # keep the data's column order
    if not selected:
        raise ValueError("Choose at least one stock.")
    monthly_returns = monthly_returns[selected]

    n = len(selected)
    weight = 1/n
    weights_series = pd.Series(weight, index=selected)

    rebalance = rebalancing_months(monthly_returns.index, rebalancing)
    start_weights = start_of_month_weights(monthly_returns, weights_series, rebalance)

    weighted_monthly_returns = monthly_returns * start_weights
    portfolio_monthly_returns_gross = weighted_monthly_returns.sum(axis=1)

    # Weights at the end of the month, before rebalancing (notebook: drifted_weights)
    drifted_weights = weighted_monthly_returns.add(start_weights).div(1 + portfolio_monthly_returns_gross, axis=0)
    monthly_turnover = drifted_weights.sub(weights_series, axis=1).abs().sum(axis=1).where(rebalance, 0.0)

    portfolio_monthly_returns = portfolio_monthly_returns_gross - monthly_turnover * transaction_cost

    return StrategyResult(weights_series=weights_series,
                          start_weights=start_weights,
                          weighted_monthly_returns=weighted_monthly_returns,
                          portfolio_monthly_returns_gross=portfolio_monthly_returns_gross,
                          monthly_turnover=monthly_turnover,
                          portfolio_monthly_returns=portfolio_monthly_returns,
                          rebalance=rebalance)


# ---------------------------------------------------------------------------
# Performance measures (same formulas as the notebook)
# ---------------------------------------------------------------------------

def annualized_return(monthly):
    return monthly.mean() * 12


def annualized_volatility(monthly):
    return monthly.std() * np.sqrt(12)


def sharpe_ratio(monthly, risk_free_monthly):
    excess_returns_monthly = (monthly - risk_free_monthly).dropna()
    return (excess_returns_monthly.mean() * 12) / (excess_returns_monthly.std() * 12**0.5)


def capm_regression(monthly, benchmark_monthly, risk_free_monthly):
    """Regression of monthly excess returns on the benchmark's monthly excess returns.

    Same result as sm.OLS(y, sm.add_constant(X)).fit() in the notebook: beta = cov / var
    and alpha = mean(y) - beta x mean(x), with the usual OLS standard errors.
    """
    y = (monthly - risk_free_monthly).dropna()
    x = (benchmark_monthly - risk_free_monthly).dropna().loc[y.index]

    beta = y.cov(x) / x.var()
    alpha = y.mean() - beta * x.mean()

    residuals = y - alpha - beta * x
    n = len(y)
    residual_variance = (residuals ** 2).sum() / (n - 2)
    sum_squares_x = ((x - x.mean()) ** 2).sum()
    alpha_se = np.sqrt(residual_variance * (1 / n + x.mean() ** 2 / sum_squares_x))
    beta_se = np.sqrt(residual_variance / sum_squares_x)
    r_squared = 1 - (residuals ** 2).sum() / ((y - y.mean()) ** 2).sum()

    return {"alpha_monthly": alpha,
            "alpha_annual": alpha * 12,
            "alpha_t": alpha / alpha_se,
            "beta": beta,
            "beta_t": beta / beta_se,
            "r_squared": r_squared,
            "months": n}


def information_ratio(monthly, benchmark_monthly):
    excess_returns_vs_benchmark = monthly - benchmark_monthly
    annualized_excess_return = excess_returns_vs_benchmark.mean() * 12
    annualized_tracking_error = excess_returns_vs_benchmark.std() * np.sqrt(12)
    return annualized_excess_return / annualized_tracking_error


def cumulative_returns(monthly):
    """Growth of 1 euro, starting at 1 one month before the first return (as in the notebook)."""
    cumulative = (1 + monthly).cumprod()
    start_date = monthly.index[0] - pd.offsets.MonthEnd(1)
    cumulative.loc[start_date] = 1
    return cumulative.sort_index()


def compute_drawdown(cum):
    peak = cum.cummax()
    dd = (cum - peak) / peak
    return dd


def longest_dd(drawdown):
    in_dd = drawdown < 0
    segments = (in_dd != in_dd.shift()).cumsum()
    return int(in_dd.groupby(segments).sum().max())


def drawdown_episodes(drawdown, count=5):
    """The count deepest drawdowns: previous peak, trough, recovery, depth and length.

    The troughs are the ones the notebook marks on its 'Worst 5 Drawdown Periods' chart.
    """
    in_dd = drawdown < 0
    episode = (in_dd != in_dd.shift()).cumsum()
    rows = []
    for _, episode_dd in drawdown[in_dd].groupby(episode[in_dd]):
        first_month = drawdown.index.get_loc(episode_dd.index[0])
        last_month = drawdown.index.get_loc(episode_dd.index[-1])
        recovered = last_month + 1 < len(drawdown)
        rows.append({"Peak": drawdown.index[first_month - 1] if first_month > 0 else None,
                     "Trough": episode_dd.idxmin(),
                     "Recovered": drawdown.index[last_month + 1] if recovered else None,
                     "Depth": episode_dd.min(),
                     "Months below peak": len(episode_dd)})
    columns = ["Peak", "Trough", "Recovered", "Depth", "Months below peak"]
    if not rows:                                  # the series never fell below a previous peak
        return pd.DataFrame(columns=columns)
    episodes = pd.DataFrame(rows, columns=columns)
    return episodes.nsmallest(count, "Depth").reset_index(drop=True)


def tail_ratio(monthly):
    lower = abs(np.percentile(monthly, 5))
    return np.percentile(monthly, 95) / lower if lower > 0 else np.nan


def outlier_loss(monthly):
    return abs(np.percentile(monthly, 1))


def rolling_alpha_beta(monthly, benchmark_monthly, risk_free_monthly, window=ROLLING_WINDOW):
    """Rolling alpha (monthly, not annualized) and beta over a moving window, as in the notebook."""
    p = (monthly - risk_free_monthly).dropna()
    s = (benchmark_monthly - risk_free_monthly).dropna().loc[p.index]

    rolling_beta = (p.rolling(window).cov(s) / s.rolling(window).var()).dropna()
    rolling_alpha = (p.rolling(window).mean() - rolling_beta * s.rolling(window).mean()).dropna()
    return rolling_alpha, rolling_beta


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def performance_table(portfolio_monthly_returns, benchmark_returns, risk_free_monthly):
    """Numbers behind the notebook's performance table.

    Columns: Portfolio and each benchmark. A benchmark against itself has alpha 0 and
    beta 1; cells the notebook shows as '-' are NaN.
    """
    rows = ["Annualized Return", "Annualized Volatility", "Sharpe Ratio"]
    for ticker in BENCHMARKS:
        short_name = BENCHMARK_SHORT_NAMES[ticker]
        rows += [f"Alpha (annualized, vs {short_name})", f"Beta (vs {short_name})",
                 f"Information Ratio (vs {short_name})"]

    columns = {"Portfolio": portfolio_monthly_returns}
    columns.update({BENCHMARKS[ticker]: benchmark_returns[ticker] for ticker in BENCHMARKS})

    table = pd.DataFrame(np.nan, index=pd.Index(rows, name="Metric"), columns=list(columns))
    for column, monthly in columns.items():
        table.loc["Annualized Return", column] = annualized_return(monthly)
        table.loc["Annualized Volatility", column] = annualized_volatility(monthly)
        table.loc["Sharpe Ratio", column] = sharpe_ratio(monthly, risk_free_monthly)

    for ticker in BENCHMARKS:
        short_name = BENCHMARK_SHORT_NAMES[ticker]
        regression = capm_regression(portfolio_monthly_returns, benchmark_returns[ticker], risk_free_monthly)
        table.loc[f"Alpha (annualized, vs {short_name})", "Portfolio"] = regression["alpha_annual"]
        table.loc[f"Beta (vs {short_name})", "Portfolio"] = regression["beta"]
        table.loc[f"Information Ratio (vs {short_name})", "Portfolio"] = \
            information_ratio(portfolio_monthly_returns, benchmark_returns[ticker])
        table.loc[f"Alpha (annualized, vs {short_name})", BENCHMARKS[ticker]] = 0.0
        table.loc[f"Beta (vs {short_name})", BENCHMARKS[ticker]] = 1.0
    return table


def risk_table(portfolio_monthly_returns, benchmark_returns):
    """Numbers behind the notebook's cumulative return and drawdown table."""
    rows = ["Cumulative Return", "Max Drawdown", "Longest Drawdown (months)",
            "Tail Ratio", "Outlier Loss (worst 1% of months)"]
    columns = {"Portfolio": portfolio_monthly_returns}
    columns.update({BENCHMARKS[ticker]: benchmark_returns[ticker] for ticker in BENCHMARKS})

    table = pd.DataFrame(np.nan, index=pd.Index(rows, name="Metric"), columns=list(columns))
    for column, monthly in columns.items():
        cumulative = cumulative_returns(monthly)
        drawdown = compute_drawdown(cumulative)
        table.loc["Cumulative Return", column] = cumulative.iloc[-1] - 1
        table.loc["Max Drawdown", column] = drawdown.min()
        table.loc["Longest Drawdown (months)", column] = longest_dd(drawdown)
        table.loc["Tail Ratio", column] = tail_ratio(monthly)
        table.loc["Outlier Loss (worst 1% of months)", column] = outlier_loss(monthly)
    return table


def regression_table(portfolio_monthly_returns, benchmark_returns, risk_free_monthly):
    """Alpha, beta and their t-statistics against each benchmark."""
    rows = {}
    for ticker in BENCHMARKS:
        regression = capm_regression(portfolio_monthly_returns, benchmark_returns[ticker], risk_free_monthly)
        rows[BENCHMARKS[ticker]] = {"Alpha (annualized)": regression["alpha_annual"],
                                    "Alpha t-stat": regression["alpha_t"],
                                    "Beta": regression["beta"],
                                    "Beta t-stat": regression["beta_t"],
                                    "R-squared": regression["r_squared"],
                                    "Months": regression["months"]}
    return pd.DataFrame(rows).T.rename_axis("Benchmark")


def turnover_summary(result):
    """Average annual turnover (two-way and one-way) and the annual cost drag, as in the notebook."""
    turnover_annual = result.monthly_turnover.mean() * 12
    cost_drag = (result.portfolio_monthly_returns_gross - result.portfolio_monthly_returns).mean() * 12
    return {"two_way": turnover_annual,
            "one_way": turnover_annual / 2,
            "cost_drag": cost_drag,
            "rebalancings": int(result.rebalance.sum())}


def cost_sensitivity(result, benchmark_monthly, risk_free_monthly, cost_levels=COST_LEVELS):
    """The notebook's transaction-cost table for the current settings."""
    rows = []
    for cost in cost_levels:
        net_returns = result.portfolio_monthly_returns_gross - result.monthly_turnover * cost
        rows.append({"Transaction Cost": cost,
                     "Annualized Return": annualized_return(net_returns),
                     "Cumulative Return": (1 + net_returns).prod() - 1,
                     "Alpha (annualized)": capm_regression(net_returns, benchmark_monthly,
                                                           risk_free_monthly)["alpha_annual"]})
    return pd.DataFrame(rows)


def breakeven_costs(portfolio_monthly_returns_gross, monthly_turnover, benchmark_monthly, risk_free_monthly):
    """Lowest cost on the notebook's grid (0% to 20% in 0.05% steps) at which
    (1) the portfolio's cumulative return falls to the benchmark's, and
    (2) alpha against the benchmark falls to zero.
    Each is None if it is not reached below 20%. The result does not depend on the
    transaction cost chosen, only on the returns before costs and the turnover.
    """
    benchmark_cumulative = (1 + benchmark_monthly).prod() - 1
    breakeven_cumulative = None
    breakeven_alpha = None

    for cost in BREAKEVEN_GRID:
        net_returns = portfolio_monthly_returns_gross - monthly_turnover * cost
        if breakeven_cumulative is None and (1 + net_returns).prod() - 1 <= benchmark_cumulative:
            breakeven_cumulative = float(cost)
        if breakeven_alpha is None and \
                capm_regression(net_returns, benchmark_monthly, risk_free_monthly)["alpha_monthly"] <= 0:
            breakeven_alpha = float(cost)
        if breakeven_cumulative is not None and breakeven_alpha is not None:
            break
    return breakeven_cumulative, breakeven_alpha


def contribution_to_return(result):
    """Each stock's contribution to the annualized return before costs (notebook: Extra analysis 3)."""
    return (result.weighted_monthly_returns.mean() * 12).sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Formatting, the same way the notebook displays its tables
# ---------------------------------------------------------------------------

def format_percent(value, decimals=2):
    return "-" if pd.isna(value) else f"{value:.{decimals}%}"


def format_number(value, decimals=2):
    return "-" if pd.isna(value) else f"{value:.{decimals}f}"


def format_table(table, percent_rows=(), integer_rows=()):
    """Turn a numeric table into the notebook's display strings: percentages and other numbers
    with 2 decimals, whole numbers for integer rows, and '-' for empty cells."""
    formatted = {}
    for column in table.columns:
        cells = []
        for row in table.index:
            value = table.loc[row, column]
            if row in integer_rows:
                cells.append("-" if pd.isna(value) else f"{int(value)}")
            elif row in percent_rows:
                cells.append(format_percent(value))
            else:
                cells.append(format_number(value))
        formatted[column] = cells
    return pd.DataFrame(formatted, index=table.index).reset_index()


def format_performance_table(table):
    percent_rows = [row for row in table.index if row.startswith(("Annualized", "Alpha"))]
    return format_table(table, percent_rows=percent_rows)


def format_risk_table(table):
    return format_table(table,
                        percent_rows=["Cumulative Return", "Max Drawdown", "Outlier Loss (worst 1% of months)"],
                        integer_rows=["Longest Drawdown (months)"])


def describe_breakeven(cost, turnover_is_zero=False):
    """Breakeven cost in words (the fix from the code review, so a missing breakeven cannot crash)."""
    if turnover_is_zero:
        return "not applicable: without rebalancing there are no trades to charge"
    if cost is None:
        return "not reached at any cost below 20%"
    if cost == 0:
        return "already reached at 0% cost"
    return f"about {cost:.2%}"
