"""Command line entry point.

  forecast-benchmark demo --out demo_data
  forecast-benchmark run --history actuals.csv --horizon 12 --default "Last year plus growth" --out outputs
  forecast-benchmark methods
"""
import argparse
import os
import sys

import pandas as pd

from .core import Settings, benchmark, summarize
from .demo import synthetic_data
from .methods import METHODS


def main(argv=None):
    p = argparse.ArgumentParser(prog="forecast-benchmark",
                                description="Run several forecast methods on history and show which one wins per account.")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="write synthetic history and benchmark it")
    d.add_argument("--out", default="demo_data")
    r = sub.add_parser("run", help="benchmark your history file")
    r.add_argument("--history", required=True, help="CSV with Account, Period (YYYY-MM), Amount")
    r.add_argument("--horizon", type=int, default=12)
    r.add_argument("--default", default="Last year plus growth", help="method your model uses today")
    r.add_argument("--out", default="outputs")
    sub.add_parser("methods", help="list the methods")
    a = p.parse_args(argv)

    if a.cmd == "methods":
        print("\n".join(METHODS))
        return 0
    if a.cmd == "demo":
        history, _ = synthetic_data()
        os.makedirs(a.out, exist_ok=True)
        history.to_csv(os.path.join(a.out, "history.csv"), index=False)
        settings, out_dir = Settings(), os.path.join(a.out, "outputs")
    else:
        history = pd.read_csv(a.history, dtype={"Period": str})
        settings, out_dir = Settings(horizon=a.horizon, default_method=a.default), a.out
    try:
        results, scores, forecast = benchmark(history, settings)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    os.makedirs(out_dir, exist_ok=True)
    results.to_csv(os.path.join(out_dir, "winners.csv"), index=False)
    scores.to_csv(os.path.join(out_dir, "validation_scores.csv"), index=False)
    forecast.to_csv(os.path.join(out_dir, "forecast.csv"), index=False)
    text = summarize(results, settings)
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
