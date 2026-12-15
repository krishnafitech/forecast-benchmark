"""Synthetic monthly actuals for accounts with different behaviours."""
import numpy as np
import pandas as pd

KINDS = ["Steady trend", "Seasonal", "Flat and noisy", "Step change", "Lumpy quarterly"]
SEASON = np.array([0.85, 0.9, 1.25, 0.95, 1.0, 1.05, 0.9, 0.95, 1.1, 1.0, 1.0, 1.05])


def series(kind, rng, months=48):
    t = np.arange(months)
    base = rng.uniform(20, 200) * 10_000
    if kind == "Steady trend":
        return base * (1 + rng.uniform(0.01, 0.02) * t) * rng.normal(1, 0.03, months)
    if kind == "Seasonal":
        return base * np.roll(SEASON, rng.integers(0, 12))[t % 12] * (1 + 0.004 * t) * rng.normal(1, 0.03, months)
    if kind == "Flat and noisy":
        return base * rng.normal(1, 0.12, months)
    if kind == "Step change":
        step = rng.integers(28, 34)
        return base * np.where(t >= step, rng.uniform(1.3, 1.6), 1.0) * rng.normal(1, 0.04, months)
    y = np.where(t % 3 == 2, base * 3, base * 0.1)
    return y * rng.normal(1, 0.08, months)


def synthetic_data(seed=32, per_kind=8, months=48):
    rng = np.random.default_rng(seed)
    periods = pd.period_range("2023-01", periods=months, freq="M").astype(str)
    rows, kinds = [], {}
    for kind in KINDS:
        for i in range(per_kind):
            acct = f"{kind.split()[0]} {i + 1:02d}"
            kinds[acct] = kind
            for p, v in zip(periods, series(kind, rng, months)):
                rows.append([acct, p, round(float(v), 2)])
    return pd.DataFrame(rows, columns=["Account", "Period", "Amount"]), kinds
