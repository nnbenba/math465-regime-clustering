"""Run every asset in assets.py whose CSV exists (or those named on the command line). Results go to results/<ticker>/."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
from assets import ASSETS
from pipeline import run_asset

want = set(sys.argv[1:])
for cfg in ASSETS:
    if want and cfg["ticker"] not in want:
        continue
    if not os.path.exists(cfg["csv"]):
        print("missing", cfg["csv"]); continue
    t0 = time.time()
    full, oos = run_asset(cfg, f"results/{cfg['ticker'].replace('^', '').replace('=', '_')}")
    print(f"\n===== {cfg['name']} ({time.time() - t0:.0f}s) =====", flush=True)
    print(full.drop(columns=["days per regime (low to high vol)", "daily vol per regime"]).round(3).to_string())
    print(oos.round(3).to_string(), flush=True)
