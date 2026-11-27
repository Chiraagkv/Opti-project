S0 = 25349.65       # NIFTY spot at the 23-Nov-2026 close, when the option chain was exported
T = 24              # trading days to expiry (24-Nov-2026 to 29-Dec-2026, NSE holidays removed)
S = 400             # in-sample scenarios
a = 0.05            # CVaR tail level
SEED = 42
TRAIN = ("2019-01-01", "2023-12-31")
TEST = ("2024-01-01", "2025-12-31")
# switch to "data/options_sample.csv" to test the pipeline without real data
OPT_FILE = "data/options.csv"
NPTS = 10           # points on the frontier
RF = 0.06 * T / 252  # 6% T-bill yield over T days (part 2)
CAP = 0.15          # max weight per option contract (part 2)
CAPS = [0.10, 0.15, 0.20, 0.30, 1.0]
S_LIST = [200, 400, 600, 800]
