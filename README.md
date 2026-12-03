# European Housing & Construction Portfolio: interactive app

Companion app to our group assignment for 2270 Financial Modeling (Nova SBE).

- **Live app:** https://housing-porfolio-app.streamlit.app/
- **Group:** BJ
- **Members:** Salvador Tavares da Silva (56860), Daniel Pereira (56586), Bernardo Fonseca (56801), Juan Negri (77878), Antonio Perez (77771), Marta Rafael (80041)

The app backtests the same strategy as our notebook and prospectus: an equal-weighted portfolio of 18 European
housing and construction stocks, in euros, from February 2011 to December 2025, compared with the STOXX Europe
600 Construction & Materials ETF and the STOXX Europe 600 ETF. With its default settings it reproduces the
notebook's numbers exactly.

## What you can change

| Setting | Options | Notebook / prospectus |
| --- | --- | --- |
| Sample period | any range of at least 24 months | Feb 2011 – Dec 2025 |
| Rebalancing to equal weights | monthly, quarterly, every six months, annually, never | monthly |
| Transaction cost | 0% to 2% of the amount traded | 0.50% |
| Benchmark for the headline comparison | Construction & Materials ETF or STOXX Europe 600 | C&M ETF |
| Stocks held | any of the 18 (equal weights over the ones kept) | all 18 |

The page then shows the annualized return, volatility, Sharpe ratio, alpha, beta, information ratio, maximum
drawdown and turnover. It has tabs for the growth of €1 against both benchmarks, the full performance tables,
the worst drawdowns, rolling 60-month alpha and beta, transaction-cost sensitivity with breakeven costs, and
each stock's contribution to return. A button resets everything to the notebook's settings.

## How to run it

**Online:** open the live app link above. If it has had no visitors for a while, Streamlit shows a "wake up"
button first; the app is back after a short wait.

**On your own computer** (Python 3.10 or newer):

```
pip install -r requirements.txt
streamlit run app.py
```

## Data

`portfolio_data.csv` holds the monthly returns the notebook computes. A cell at the end of the notebook writes
it, so the app uses exactly the notebook's data:

- one column per stock: monthly total return in EUR, from Yahoo Finance prices adjusted for dividends and splits,
  converted at month-end exchange rates
- `EXV8.DE` and `EXSA.DE`: the two benchmark ETFs' monthly returns
- `RF`: the monthly risk-free return (ECB 3-month AAA euro area government yield, lagged one month)

The app reads this file instead of downloading from Yahoo Finance itself, for two reasons. Yahoo Finance often
refuses requests from Streamlit's servers, and the file guarantees the app shows the same numbers as the notebook
and prospectus. The notebook itself retrieves all data through the Yahoo Finance and ECB APIs.

`sample_data.csv` contains made-up returns, only for testing the app before the real file is uploaded. While the
app is using it, a warning says so at the top of the page. Once `portfolio_data.csv` is uploaded, the app uses
that instead, and `sample_data.csv` can be deleted.

## Method

All calculations are in `strategy.py` and use the notebook's formulas:

- annualized return = mean monthly return × 12; annualized volatility = monthly standard deviation × √12
- Sharpe ratio = annualized mean excess return over the risk-free rate ÷ annualized volatility of excess returns
- alpha and beta: OLS regression of the portfolio's monthly excess return on the benchmark's; alpha is annualized
  (× 12), beta is not
- information ratio = annualized mean of (portfolio − benchmark) ÷ annualized standard deviation of the difference
- transaction costs: in each rebalancing month, cost × turnover is deducted from the return, where turnover is the
  sum of absolute weight changes (buys plus sells); the first purchase is not charged
- between rebalancings, each stock's weight drifts with its return

## Files

| File | What it is |
| --- | --- |
| `app.py` | the web page: sidebar, charts and tables |
| `strategy.py` | all calculations, following the notebook |
| `portfolio_data.csv` | the notebook's monthly returns (from the notebook's export cell) |
| `sample_data.csv` | made-up test data, used only until `portfolio_data.csv` is uploaded |
| `requirements.txt` | Python packages the app needs |

## Use of AI

[Describe your use, e.g.: The app code was written with the help of Claude (Anthropic). We checked that, with the
notebook's settings, every number the app shows equals the notebook's.]
