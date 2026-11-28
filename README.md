# CVaR options portfolio for NIFTY 50

This project builds a long-only portfolio of NIFTY 50 index options that minimises CVaR at the 5% level for a given target return. Scenarios are bootstrapped from historical 24-trading-day NIFTY returns (2019-2023), the problem is solved as the Rockafellar-Uryasev LP, and each solution is checked against its KKT conditions using the duals from the solver. The portfolios are then evaluated out of sample on 2024-2025 windows. Part 2 repeats this with NIFTY, a gold ETF (GOLDBEES), cash earning a 6% T-bill rate and a 15% cap per option, and uses the dual of the cap to measure what the cap costs. Out-of-sample CVaR equals in-sample CVaR at most frontier points because the held calls expire worthless in more than 5% of both the training and test windows, so the worst-5% loss is just the premium at risk.

Setup: `pip install -r requirements.txt`. Daily prices are cached in `data/prices.csv`; `yfinance` is only called if that file is missing.

Data: `data/options.csv` holds the 29-Dec-2026 NIFTY monthly contracts (strikes 25000-25600, last traded prices at the 23-Nov-2026 close, spot 25349.65), taken from the NSE option chain. To use another expiry, fill it in from the NSE option chain page. Use one monthly expiry, 6-8 near-the-money calls and puts, and the last traded price as the premium (columns `strike,type,premium,lot`, with `type` set to `C` or `P`). Set `S0` in the first code cell of `main.ipynb` to the spot price at the time of the export and `T` to the number of trading days to expiry.

Run: open `main.ipynb` and run all cells (`jupyter nbconvert --to notebook --execute --inplace main.ipynb` from the command line).

Code: everything is in `main.ipynb`: constants, data and scenarios, the LP, frontier and KKT checks, both experiments and the plots.

Outputs in `out/`:
- Part 1: `frontier.csv`, `weights.csv`, `stability.csv`, `frontier.png`, `gamma.png`, `weights.png`, `lambda.png`, `hist.png`
- Part 2: `frontier2.csv`, `weights2.csv`, `caps.csv`, `frontier2.png`, `weights2.png`
