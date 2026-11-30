"""
Streamlit app for the European housing & construction portfolio.

The page lets the reader change the strategy's main assumptions (sample period,
rebalancing frequency, transaction cost, benchmark and which stocks are held) and see
how performance against the benchmarks changes. All calculations are in strategy.py and
follow the notebook (FM_Assigment.ipynb): with the notebook's settings, every number on
this page equals the notebook's.

Run it locally with:   streamlit run app.py
"""

from pathlib import Path

import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

import strategy as sg

APP_TITLE = "European Housing & Construction Portfolio"
APP_FOLDER = Path(__file__).parent

st.set_page_config(page_title=APP_TITLE, layout="wide")

SERIES_COLORS = {"Portfolio": "C0", "EXV8.DE": "C1", "EXSA.DE": "C2"}   # same colours as the notebook's chart

REBALANCING_PHRASES = {             # used in the "changed from the notebook" note
    "Monthly": "monthly rebalancing",
    "Quarterly": "quarterly rebalancing",
    "Every six months": "rebalancing every six months",
    "Annually": "annual rebalancing",
    "Never (buy and hold)": "no rebalancing (buy and hold)",
}


# ---------------------------------------------------------------------------
# Data and cached calculations
# ---------------------------------------------------------------------------

def find_data_file():
    """The notebook's data file if it has been uploaded, otherwise the made-up sample."""
    for file_name, is_sample in [(sg.DATA_FILE, False), (sg.SAMPLE_DATA_FILE, True)]:
        path = APP_FOLDER / file_name
        if path.exists():
            return path, is_sample
    return None, False


@st.cache_data(show_spinner="Loading the data...")
def load_app_data(path, last_modified):
    """Read and check the data file once. last_modified is part of the cache key,
    so the app picks up a newly uploaded file."""
    return sg.load_data(path)


@st.cache_data(show_spinner=False)
def cached_breakeven(portfolio_monthly_returns_gross, monthly_turnover, benchmark_monthly, risk_free_monthly):
    """The breakeven search takes about half a second and does not depend on the cost
    chosen, so it is reused while only the transaction cost slider moves."""
    return sg.breakeven_costs(portfolio_monthly_returns_gross, monthly_turnover, benchmark_monthly, risk_free_monthly)


def new_chart(title, ylabel, percent_axis=False):
    """An empty chart in the notebook's style. Figure objects (not pyplot) are safe in a web app."""
    fig = Figure(figsize=(11, 5), layout="constrained")
    ax = fig.subplots()
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if percent_axis:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    return fig, ax


def month_text(date):
    """Timestamp -> 'Feb 2011'; an empty date means the drawdown has not been recovered."""
    return "not yet" if pd.isna(date) else date.strftime("%b %Y")


# ---------------------------------------------------------------------------
# Load the data
# ---------------------------------------------------------------------------

st.title(APP_TITLE)
st.caption("An equal-weighted portfolio of European housing and construction stocks, backtested with monthly "
           "returns in euros. Change the assumptions in the sidebar and every result below updates.")

data_path, using_sample = find_data_file()
if data_path is None:
    st.error(f"No data file found. Upload **{sg.DATA_FILE}**, made by the notebook's export cell, "
             "to the repository next to app.py.")
    st.stop()

try:
    monthly_returns, benchmark_returns, risk_free_monthly = load_app_data(str(data_path),
                                                                          data_path.stat().st_mtime)
except (ValueError, OSError) as error:
    st.error(f"The data file could not be used. {error}")
    st.stop()

if using_sample:
    st.warning("**This is made-up test data, not the portfolio's real returns.** Upload "
               f"{sg.DATA_FILE} from the notebook's export cell to show the real results.")

all_stocks = list(monthly_returns.columns)
labels = sg.month_labels(monthly_returns.index)

NOTEBOOK_SETTINGS = {
    "period": (labels[0], labels[-1]),
    "rebalancing": sg.NOTEBOOK_REBALANCING,
    "cost_pct": sg.TRANSACTION_COST * 100,      # the slider works in percent
    "benchmark": "EXV8.DE",
    "stocks": all_stocks,
}


# ---------------------------------------------------------------------------
# Sidebar: the assumptions
# ---------------------------------------------------------------------------

def reset_settings():
    """Button callback: put every setting back to the notebook's."""
    for key, value in NOTEBOOK_SETTINGS.items():
        st.session_state[key] = list(value) if isinstance(value, list) else value


def prepare_settings():
    """Start from the notebook's settings, and replace any saved setting that does not fit the data."""
    for key, value in NOTEBOOK_SETTINGS.items():
        if key not in st.session_state:
            st.session_state[key] = list(value) if isinstance(value, list) else value

    try:
        start, end = st.session_state["period"]
        period_ok = start in labels and end in labels and start <= end
    except (TypeError, ValueError):
        period_ok = False
    if not period_ok:
        st.session_state["period"] = NOTEBOOK_SETTINGS["period"]
    if st.session_state["rebalancing"] not in sg.REBALANCING_OPTIONS:
        st.session_state["rebalancing"] = NOTEBOOK_SETTINGS["rebalancing"]
    if not 0 <= st.session_state["cost_pct"] <= 2:
        st.session_state["cost_pct"] = NOTEBOOK_SETTINGS["cost_pct"]
    if st.session_state["benchmark"] not in sg.BENCHMARKS:
        st.session_state["benchmark"] = NOTEBOOK_SETTINGS["benchmark"]
    valid_stocks = [ticker for ticker in st.session_state["stocks"] if ticker in all_stocks]
    if valid_stocks != st.session_state["stocks"]:
        st.session_state["stocks"] = valid_stocks


prepare_settings()

with st.sidebar:
    st.header("Assumptions")
    start_label, end_label = st.select_slider(
        "Sample period", options=labels, format_func=sg.format_month, key="period",
        help=f"Months included in the backtest. The notebook uses {sg.format_month(labels[0])} "
             f"to {sg.format_month(labels[-1])}.")
    rebalancing = st.selectbox(
        "Rebalancing to equal weights", options=list(sg.REBALANCING_OPTIONS), key="rebalancing",
        help="How often the portfolio is traded back to equal weights. In between, each stock's weight "
             "drifts with its return. The notebook rebalances monthly.")
    cost_pct = st.slider(
        "Transaction cost (% of the amount traded)", min_value=0.0, max_value=2.0, step=0.05,
        format="%.2f", key="cost_pct",
        help="Charged on every euro bought or sold when rebalancing. The notebook uses 0.50%.")
    benchmark_ticker = st.radio(
        "Benchmark", options=list(sg.BENCHMARKS), format_func=lambda ticker: sg.BENCHMARKS[ticker],
        key="benchmark",
        help="Used for the headline comparison, alpha, beta, the information ratio, the rolling "
             "regressions and the cost analysis. The performance tables always show both benchmarks.")
    stocks = st.multiselect(
        "Stocks in the portfolio", options=all_stocks, format_func=sg.company_label, key="stocks",
        help=f"The equal weights are spread over the stocks you keep. The notebook holds all {len(all_stocks)}.")
    st.button("Reset to the notebook's settings", on_click=reset_settings)
    st.caption(f"Data: monthly returns in EUR, {sg.format_month(labels[0])} to {sg.format_month(labels[-1])}, "
               "from Yahoo Finance and the ECB via the notebook.")


# ---------------------------------------------------------------------------
# Check the choices and run the strategy
# ---------------------------------------------------------------------------

if not stocks:
    st.warning("Choose at least one stock in the sidebar.")
    st.stop()

period_returns = sg.select_period(monthly_returns, start_label, end_label)
if len(period_returns) < sg.MIN_MONTHS:
    st.warning(f"Choose a sample period of at least {sg.MIN_MONTHS} months; the current one has "
               f"{len(period_returns)}.")
    st.stop()
period_benchmarks = sg.select_period(benchmark_returns, start_label, end_label)
period_rf = sg.select_period(risk_free_monthly, start_label, end_label)

transaction_cost = cost_pct / 100
result = sg.run_strategy(period_returns, stocks, rebalancing, transaction_cost)
portfolio_monthly_returns = result.portfolio_monthly_returns

monthly_benchmark_returns = period_benchmarks[benchmark_ticker]
benchmark_name = sg.BENCHMARKS[benchmark_ticker]
short_name = sg.BENCHMARK_SHORT_NAMES[benchmark_ticker]

performance = sg.performance_table(portfolio_monthly_returns, period_benchmarks, period_rf)
risk = sg.risk_table(portfolio_monthly_returns, period_benchmarks)
regression = sg.capm_regression(portfolio_monthly_returns, monthly_benchmark_returns, period_rf)
turnover = sg.turnover_summary(result)

# What differs from the notebook
strategy_changes = []
if rebalancing != NOTEBOOK_SETTINGS["rebalancing"]:
    strategy_changes.append(f"{REBALANCING_PHRASES[rebalancing]} instead of monthly rebalancing")
if round(cost_pct, 4) != round(NOTEBOOK_SETTINGS["cost_pct"], 4):
    strategy_changes.append(f"a {cost_pct:.2f}% transaction cost instead of 0.50%")
if set(stocks) != set(all_stocks):
    strategy_changes.append(f"{len(stocks)} of the {len(all_stocks)} stocks")
other_changes = []
if (start_label, end_label) != tuple(NOTEBOOK_SETTINGS["period"]):
    other_changes.append(f"the period {sg.format_month(start_label)} to {sg.format_month(end_label)} instead of "
                         f"{sg.format_month(labels[0])} to {sg.format_month(labels[-1])}")
if benchmark_ticker != NOTEBOOK_SETTINGS["benchmark"]:
    other_changes.append(f"the {benchmark_name} as the headline benchmark")
changes = strategy_changes + other_changes

if not changes:
    if not using_sample:
        st.success("These are the notebook's settings, so every number below matches the notebook "
                   "and the prospectus.")
else:
    st.info("Compared with the notebook, you are using " + "; ".join(changes) +
            ". The reset button in the sidebar goes back to the notebook's settings.")


# ---------------------------------------------------------------------------
# Headline numbers
# ---------------------------------------------------------------------------

st.subheader(f"Results, {sg.format_month(start_label)} to {sg.format_month(end_label)}")

p_return = performance.loc["Annualized Return", "Portfolio"]
b_return = performance.loc["Annualized Return", benchmark_name]
p_volatility = performance.loc["Annualized Volatility", "Portfolio"]
b_volatility = performance.loc["Annualized Volatility", benchmark_name]
p_sharpe = performance.loc["Sharpe Ratio", "Portfolio"]
b_sharpe = performance.loc["Sharpe Ratio", benchmark_name]
p_drawdown = risk.loc["Max Drawdown", "Portfolio"]
b_drawdown = risk.loc["Max Drawdown", benchmark_name]

row_1 = st.columns(4)
row_1[0].metric("Annualized return", sg.format_percent(p_return),
                delta=f"{(p_return - b_return) * 100:+.2f} pp vs {short_name}",
                help="Mean monthly return x 12, after transaction costs.")
row_1[1].metric("Annualized volatility", sg.format_percent(p_volatility),
                delta=f"{(p_volatility - b_volatility) * 100:+.2f} pp vs {short_name}", delta_color="inverse",
                help="Standard deviation of monthly returns x sqrt(12).")
row_1[2].metric("Sharpe ratio", sg.format_number(p_sharpe),
                delta=f"{p_sharpe - b_sharpe:+.2f} vs {short_name}",
                help="Annualized excess return over the risk-free rate divided by its annualized volatility.")
row_1[3].metric("Max drawdown", sg.format_percent(p_drawdown),
                delta=f"{(p_drawdown - b_drawdown) * 100:+.2f} pp vs {short_name}",
                help="Largest fall from a previous peak.")

row_2 = st.columns(4)
row_2[0].metric(f"Alpha vs {short_name} (annualized)", sg.format_percent(regression["alpha_annual"]),
                help=f"Return not explained by the benchmark (regression of monthly excess returns). "
                     f"t-statistic {regression['alpha_t']:.2f}: roughly, above 2 in absolute value is "
                     "statistically significant at 5%.")
row_2[1].metric(f"Beta vs {short_name}", sg.format_number(regression["beta"]),
                help="Sensitivity to the benchmark's excess return. Not annualized.")
row_2[2].metric(f"Information ratio vs {short_name}",
                sg.format_number(sg.information_ratio(portfolio_monthly_returns, monthly_benchmark_returns)),
                help="Annualized mean return above the benchmark divided by the annualized tracking error.")
row_2[3].metric("Turnover a year (two-way)", sg.format_percent(turnover["two_way"]),
                help=f"Buys plus sells as a share of the portfolio. One-way: "
                     f"{sg.format_percent(turnover['one_way'])}. Cost drag: "
                     f"{sg.format_percent(turnover['cost_drag'])} a year.")


# ---------------------------------------------------------------------------
# Detail tabs
# ---------------------------------------------------------------------------

(tab_growth, tab_measures, tab_drawdowns, tab_rolling,
 tab_costs, tab_holdings, tab_method) = st.tabs(["Growth of €1", "Performance measures", "Drawdowns",
                                                 "Rolling alpha & beta", "Transaction costs", "Holdings",
                                                 "Method & data"])

with tab_growth:
    fig, ax = new_chart("Portfolio vs. Benchmarks Cumulative Returns", "Cumulative Return")
    cumulative_portfolio = sg.cumulative_returns(portfolio_monthly_returns)
    ax.plot(cumulative_portfolio.index, cumulative_portfolio.values, label="Portfolio",
            color=SERIES_COLORS["Portfolio"], linewidth=1.8)
    for ticker, name in sg.BENCHMARKS.items():
        cumulative_benchmark = sg.cumulative_returns(period_benchmarks[ticker])
        ax.plot(cumulative_benchmark.index, cumulative_benchmark.values, label=name,
                color=SERIES_COLORS[ticker], linewidth=1.2)
    if strategy_changes:
        notebook_result = sg.run_strategy(period_returns, all_stocks)
        cumulative_notebook = sg.cumulative_returns(notebook_result.portfolio_monthly_returns)
        ax.plot(cumulative_notebook.index, cumulative_notebook.values, label="Portfolio with the notebook's settings",
                color="grey", linestyle="--", linewidth=1.2)
    ax.legend()
    st.pyplot(fig)
    st.caption("What 1 euro invested one month before the first return grew to. The portfolio is after "
               "transaction costs; the benchmarks are ETFs, so their returns are after fund fees.")

with tab_measures:
    st.markdown("**Performance measures**")
    st.dataframe(sg.format_performance_table(performance), hide_index=True)
    st.markdown("**Cumulative return and drawdowns**")
    st.dataframe(sg.format_risk_table(risk), hide_index=True)

    with st.expander("Regression details: alpha and beta with t-statistics"):
        regressions = sg.regression_table(portfolio_monthly_returns, period_benchmarks, period_rf)
        st.dataframe(pd.DataFrame({
            "Benchmark": regressions.index,
            "Alpha (annualized)": [sg.format_percent(v) for v in regressions["Alpha (annualized)"]],
            "Alpha t-stat": [sg.format_number(v) for v in regressions["Alpha t-stat"]],
            "Beta": [sg.format_number(v) for v in regressions["Beta"]],
            "Beta t-stat": [sg.format_number(v) for v in regressions["Beta t-stat"]],
            "R-squared": [sg.format_number(v) for v in regressions["R-squared"]],
            "Months": [f"{int(v)}" for v in regressions["Months"]],
        }), hide_index=True)
        st.caption("Monthly excess returns of the portfolio regressed on the benchmark's monthly excess returns, "
                   "with ordinary least squares standard errors, as in the notebook.")

    st.caption("Annualized return = mean monthly return x 12; volatility = monthly standard deviation x sqrt(12). "
               "The Sharpe ratio and the regressions use returns above the risk-free rate (ECB 3-month AAA "
               "yield, lagged one month). The information ratio uses returns above the benchmark. Tail ratio = "
               "95th percentile of monthly returns / absolute value of the 5th percentile; outlier loss = "
               "absolute value of the 1st percentile.")

    download = pd.DataFrame({"Portfolio before costs": result.portfolio_monthly_returns_gross,
                             "Turnover (two-way)": result.monthly_turnover,
                             "Portfolio after costs": portfolio_monthly_returns})
    for ticker, name in sg.BENCHMARKS.items():
        download[name] = period_benchmarks[ticker]
    download["Risk-free"] = period_rf
    download.index.name = "Date"
    st.download_button("Download these monthly returns (CSV)", data=download.to_csv().encode("utf-8"),
                       file_name="portfolio_monthly_returns.csv", mime="text/csv")

with tab_drawdowns:
    drawdown_portfolio = sg.compute_drawdown(sg.cumulative_returns(portfolio_monthly_returns))
    drawdown_benchmark = sg.compute_drawdown(sg.cumulative_returns(monthly_benchmark_returns))
    episodes = sg.drawdown_episodes(drawdown_portfolio)

    fig, ax = new_chart("Drawdowns (fall from the previous peak)", "Drawdown", percent_axis=True)
    ax.plot(drawdown_portfolio.index, drawdown_portfolio.values, label="Portfolio",
            color=SERIES_COLORS["Portfolio"], linewidth=1.8)
    ax.plot(drawdown_benchmark.index, drawdown_benchmark.values, label=benchmark_name,
            color=SERIES_COLORS[benchmark_ticker], linewidth=1.2)
    for trough in episodes["Trough"]:
        ax.axvline(trough, color="red", linestyle="--", alpha=0.6)
    ax.legend()
    st.pyplot(fig)
    st.caption("Red dashed lines mark the troughs of the portfolio's five worst drawdowns, as in the notebook.")

    st.markdown("**The portfolio's five worst drawdowns**")
    if episodes.empty:
        st.write("The portfolio never fell below a previous peak in this period.")
    else:
        st.dataframe(pd.DataFrame({
            "Fall from peak": [sg.format_percent(v) for v in episodes["Depth"]],
            "Peak": [month_text(d) for d in episodes["Peak"]],
            "Trough": [month_text(d) for d in episodes["Trough"]],
            "Back at the peak": [month_text(d) for d in episodes["Recovered"]],
            "Months below peak": [f"{int(v)}" for v in episodes["Months below peak"]],
        }), hide_index=True)

with tab_rolling:
    rolling_alpha, rolling_beta = sg.rolling_alpha_beta(portfolio_monthly_returns, monthly_benchmark_returns,
                                                        period_rf)
    if rolling_beta.empty:
        st.info(f"Rolling {sg.ROLLING_WINDOW}-month regressions need at least {sg.ROLLING_WINDOW} months. "
                "Choose a longer sample period.")
    else:
        fig, ax = new_chart(f"Rolling Beta vs {short_name} ({sg.ROLLING_WINDOW}-month window)", "Beta")
        ax.plot(rolling_beta.index, rolling_beta.values, label="Rolling Beta")
        ax.axhline(1, color="black", linewidth=0.8)
        ax.legend()
        st.pyplot(fig)

        fig, ax = new_chart(f"Rolling Alpha vs {short_name} ({sg.ROLLING_WINDOW}-month window)",
                            "Annualized Alpha", percent_axis=True)
        ax.plot(rolling_alpha.index, rolling_alpha.values * 12, label="Rolling Alpha (annualized)")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.legend()
        st.pyplot(fig)
        st.caption(f"Each point uses the previous {sg.ROLLING_WINDOW} months. Most recent: alpha "
                   f"{sg.format_percent(rolling_alpha.iloc[-1] * 12)} a year, beta "
                   f"{sg.format_number(rolling_beta.iloc[-1])}.")

with tab_costs:
    cost_columns = st.columns(3)
    cost_columns[0].metric("Turnover a year, two-way", sg.format_percent(turnover["two_way"]),
                           help="Buys plus sells, as a share of the portfolio.")
    cost_columns[1].metric("Turnover a year, one-way", sg.format_percent(turnover["one_way"]),
                           help="Half the two-way figure: the way funds usually quote turnover.")
    cost_columns[2].metric("Cost drag a year", sg.format_percent(turnover["cost_drag"]),
                           help="Return lost to transaction costs at the cost chosen in the sidebar.")
    st.caption(f"{turnover['rebalancings']} rebalancings in this period ({rebalancing.lower()}).")

    st.markdown(f"**Results at different transaction costs** (alpha vs the {benchmark_name})")
    cost_table = sg.cost_sensitivity(result, monthly_benchmark_returns, period_rf)
    st.dataframe(pd.DataFrame({
        "Transaction Cost": [sg.format_percent(v) for v in cost_table["Transaction Cost"]],
        "Annualized Return": [sg.format_percent(v) for v in cost_table["Annualized Return"]],
        "Cumulative Return": [sg.format_percent(v) for v in cost_table["Cumulative Return"]],
        f"Alpha (annualized, vs {short_name})": [sg.format_percent(v) for v in cost_table["Alpha (annualized)"]],
    }), hide_index=True)

    turnover_is_zero = bool((result.monthly_turnover == 0).all())
    if turnover_is_zero:
        breakeven_cumulative, breakeven_alpha = None, None
    else:
        breakeven_cumulative, breakeven_alpha = cached_breakeven(result.portfolio_monthly_returns_gross,
                                                                 result.monthly_turnover,
                                                                 monthly_benchmark_returns, period_rf)
    benchmark_cumulative = (1 + monthly_benchmark_returns).prod() - 1
    st.markdown(
        f"- **Breakeven cost**, where the cumulative return falls to the {benchmark_name}'s "
        f"{sg.format_percent(benchmark_cumulative)}: "
        f"{sg.describe_breakeven(breakeven_cumulative, turnover_is_zero)}\n"
        f"- **Breakeven cost**, where alpha vs the {benchmark_name} falls to zero: "
        f"{sg.describe_breakeven(breakeven_alpha, turnover_is_zero)}")
    st.caption("As in the notebook, each rebalancing month's return is reduced by cost x turnover, and buying "
               "the portfolio at the start is not charged.")

with tab_holdings:
    contribution = sg.contribution_to_return(result)
    total_contribution = contribution.sum()
    st.dataframe(pd.DataFrame({
        "Company": [sg.COMPANIES.get(t, (t, "-"))[0] for t in contribution.index],
        "Country": [sg.COMPANIES.get(t, (t, "-"))[1] for t in contribution.index],
        "Ticker": list(contribution.index),
        "Target weight": [sg.format_percent(result.weights_series[t]) for t in contribution.index],
        "Average weight held": [sg.format_percent(result.start_weights[t].mean()) for t in contribution.index],
        "Contribution to annual return": [sg.format_percent(v) for v in contribution],
        "Share of total": [f"{v / total_contribution:.1%}" if total_contribution != 0 else "-"
                           for v in contribution],
    }), hide_index=True)
    st.caption("Contribution = each stock's weight x return, averaged over the months and x 12, before "
               "transaction costs (the notebook's concentration analysis). The average weight differs from the "
               "target only when the portfolio is not rebalanced every month.")

    fig = Figure(figsize=(11, 5), layout="constrained")
    ax = fig.subplots()
    ax.bar(contribution.index, contribution.values)
    ax.set_title("Contribution of Each Stock to the Portfolio's Annual Return")
    ax.set_xlabel("Stock")
    ax.set_ylabel("Contribution to Annual Return")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.tick_params(axis="x", labelrotation=45)
    for tick_label in ax.get_xticklabels():
        tick_label.set_horizontalalignment("right")      # rotated labels end under their bar
        tick_label.set_rotation_mode("anchor")
    ax.grid(True, axis="y", alpha=0.3)
    st.pyplot(fig)

with tab_method:
    st.markdown(f"""
**Strategy.** The portfolio holds {len(all_stocks)} European housing and construction companies (homebuilders,
building materials and building products) in equal weights, 1/n each. In the notebook it is rebalanced back to
equal weights at the end of every month. Here you can choose less frequent rebalancing: between rebalancings
each stock's weight drifts with its return.

**Data.** Monthly returns in euros from {sg.format_month(labels[0])} to {sg.format_month(labels[-1])}
({len(labels)} months). The notebook downloads the prices from Yahoo Finance (adjusted for dividends and splits),
converts them to euros at month-end exchange rates and saves the returns for this app, so the app uses exactly
the notebook's data. Benchmarks: the iShares ETFs on the STOXX Europe 600 Construction & Materials index (EXV8)
and on the STOXX Europe 600 (EXSA). Risk-free rate: the ECB's 3-month AAA euro area government yield, converted
to a monthly return and lagged one month, so each month uses the rate known at its start.

**Calculations** (in strategy.py, the same formulas as the notebook):
- Annualized return = mean monthly return x 12; annualized volatility = monthly standard deviation x sqrt(12).
- Sharpe ratio = annualized mean excess return over the risk-free rate / annualized volatility of excess returns.
- Alpha and beta: regression of the portfolio's monthly excess return on the benchmark's. Alpha is annualized
  (x 12); beta is not.
- Information ratio = annualized mean of (portfolio - benchmark) / annualized standard deviation of the difference.
- Transaction costs: at each rebalancing, cost x turnover is deducted, where turnover is the sum of the absolute
  changes in weight (buys plus sells). The first purchase is not charged.

**Limitations.** The companies were chosen with today's knowledge of which firms are large and successful, so
the backtest carries survivorship and look-ahead bias. Transaction costs are a simple flat rate. Past performance
does not guarantee future results.
""")


st.divider()
st.caption(f"Data file: {data_path.name} · {len(all_stocks)} stocks · {sg.format_month(labels[0])} to "
           f"{sg.format_month(labels[-1])} · calculations in strategy.py follow the notebook.")
