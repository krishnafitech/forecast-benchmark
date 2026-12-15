"""Run several forecast methods on account history and pick a winner per account.

Protocol, per account, with horizon h (default 12 months):
  1. Selection: fit every method on history up to the last 2h months,
     score it on the next h months (validation).
  2. Pick the method with the lowest validation WAPE.
  3. Test: refit the pick on everything before the last h months and score it
     on the last h months, which were not used to choose it. Do the same for
     the default method, so the gain is measured on unseen data.
  4. Forecast: refit the pick on all history and forecast the next h months.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .methods import METHODS, wape

REQUIRED = ["Account", "Period", "Amount"]


@dataclass
class Settings:
    horizon: int = 12
    default_method: str = "Last year plus growth"


def validate(df, s):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"History file is missing columns: {', '.join(missing)}")
    if s.default_method not in METHODS:
        raise ValueError(f"Unknown default method: {s.default_method}")


def to_series(history):
    h = history.copy()
    h["Period"] = pd.PeriodIndex(pd.to_datetime(h["Period"].astype(str)), freq="M")
    h["Amount"] = pd.to_numeric(h["Amount"], errors="coerce")
    wide = h.pivot_table(index="Period", columns="Account", values="Amount", aggfunc="sum").sort_index()
    full = pd.period_range(wide.index.min(), wide.index.max(), freq="M")
    return wide.reindex(full)


def _score_all(y, cut, h):
    """Fit every method on y[:cut] and score on y[cut:cut+h]."""
    scores = {}
    for name, fn in METHODS.items():
        f = fn(y[:cut], h)
        scores[name] = np.nan if f is None else wape(y[cut:cut + h], f)
    return scores


def benchmark(history, settings=None):
    """Return (results per account, validation scores per account and method, forecasts)."""
    s = settings or Settings()
    validate(history, s)
    wide = to_series(history)
    h = s.horizon
    results, scores_rows, fc_rows = [], [], []
    future = pd.period_range(wide.index.max() + 1, periods=h, freq="M")

    for acct in wide.columns:
        series = wide[acct]
        first = series.first_valid_index()
        y = series.loc[first:].fillna(0.0).to_numpy(dtype=float)
        n = len(y)
        if n < 2 * h + 3:
            results.append({"Account": acct, "Months": n, "Winner": "Insufficient history"})
            continue
        val = _score_all(y, n - 2 * h, h)
        for m, v in val.items():
            scores_rows.append({"Account": acct, "Method": m, "Validation_WAPE": v})
        ranked = sorted(((v, m) for m, v in val.items() if np.isfinite(v)))
        winner = ranked[0][1]
        runner_up = ranked[1][1] if len(ranked) > 1 else ""

        test_y = y[n - h:]
        pick_fc = METHODS[winner](y[:n - h], h)
        default_fc = METHODS[s.default_method](y[:n - h], h)
        pick_test = wape(test_y, pick_fc)
        default_test = wape(test_y, default_fc) if default_fc is not None else np.nan
        results.append({
            "Account": acct, "Months": n, "Winner": winner, "Runner_Up": runner_up,
            "Validation_WAPE": round(ranked[0][0], 4),
            "Test_WAPE": round(pick_test, 4),
            "Default_Test_WAPE": round(default_test, 4) if np.isfinite(default_test) else np.nan,
            "Gain_vs_Default": round(default_test - pick_test, 4) if np.isfinite(default_test) else np.nan,
        })
        for p, v in zip(future, METHODS[winner](y, h)):
            fc_rows.append({"Account": acct, "Period": str(p), "Forecast": round(float(v), 2), "Method": winner})

    results = pd.DataFrame(results)
    scores = pd.DataFrame(scores_rows)
    if not scores.empty:
        scores["Validation_WAPE"] = scores["Validation_WAPE"].round(4)
    return results, scores, pd.DataFrame(fc_rows)


def summarize(results, settings=None):
    s = settings or Settings()
    ok = results[results["Winner"] != "Insufficient history"]
    lines = ["# Forecast benchmark", "",
             f"Accounts: {len(results)}. Benchmarked: {len(ok)}. Horizon: {s.horizon} months.",
             f"Default method: {s.default_method}.", ""]
    if ok.empty:
        return "\n".join(lines + ["No account has enough history (needs at least 2 x horizon + 3 months)."]) + "\n"
    beat = ok[ok["Gain_vs_Default"] > 0]
    lines += [f"Median test WAPE, picked method: {ok['Test_WAPE'].median():.1%}.",
              f"Median test WAPE, default method: {ok['Default_Test_WAPE'].median():.1%}.",
              f"Accounts where the pick beat the default on unseen months: {len(beat)} of {len(ok)}.", "",
              "| Method | Accounts won |", "|---|---|"]
    for m, c in ok["Winner"].value_counts().items():
        lines.append(f"| {m} | {c} |")
    return "\n".join(lines) + "\n"
