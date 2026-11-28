# Index Options Portfolio Optimization via CVaR

**Team:** Three men in a boat  
**Members:**
- Chiraag K V (`BA2025009`)
- Utkarsh Gupta (`BA2025053`)
- Vivekanand Reddy (`BA2025058`)

## Description
This project formulates and solves a long-only tail-risk-aware portfolio optimization problem over NIFTY 50 monthly index options. Using the Rockafellar–Uryasev epigraph linearization at $\alpha = 0.05$ with a 15% per-option weight cap, the linear program minimizes $\text{CVaR}_{0.05}$ on 400 bootstrapped 24-trading-day scenarios (2019–2023), verifies empirical CVaR and KKT conditions, and evaluates performance out-of-sample on 2024–2025 windows.

## Libraries Used
- `numpy`
- `pandas`
- `yfinance`
- `cvxpy`
- `matplotlib`

## Setup & Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run main.ipynb

