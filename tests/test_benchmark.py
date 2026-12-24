import numpy as np
import pandas as pd
import pytest

from forecast_benchmark.cli import main
from forecast_benchmark.core import Settings, benchmark
from forecast_benchmark.demo import synthetic_data
from forecast_benchmark.methods import METHODS, trend_seasonal, wape


def test_wape():
    assert wape(np.array([100.0, 100.0]), np.array([90.0, 110.0])) == pytest.approx(0.1)


def test_every_method_returns_horizon_length():
    y = np.linspace(100, 200, 36)
    for name, fn in METHODS.items():
        f = fn(y, 12)
        assert f is not None and len(f) == 12, name


def test_trend_seasonal_recovers_pattern():
    t = np.arange(48)
    season = np.tile([0, 5, 10, 5, 0, -5, -10, -5, 0, 5, 0, -5], 4)
    y = 100 + 2 * t + season
    f = trend_seasonal(y[:36], 12)
    assert np.allclose(f, y[36:], atol=1e-6)


def test_pick_beats_default_overall():
    history, _ = synthetic_data()
    results, _, _ = benchmark(history)
    assert results["Test_WAPE"].median() < results["Default_Test_WAPE"].median()


def test_seasonal_and_trend_accounts_pick_fitting_methods():
    history, kinds = synthetic_data()
    results = benchmark(history)[0].set_index("Account")
    seasonal_ok = {"Same month last year", "Last year plus growth", "Trend plus seasonality"}
    seasonal = [a for a, k in kinds.items() if k == "Seasonal"]
    assert np.mean([results.loc[a, "Winner"] in seasonal_ok for a in seasonal]) >= 0.75
    trend = [a for a, k in kinds.items() if k == "Steady trend"]
    trend_ok = {"Linear trend", "Holt smoothing", "Trend plus seasonality", "Last year plus growth"}
    assert np.mean([results.loc[a, "Winner"] in trend_ok for a in trend]) >= 0.75


def test_short_history_is_marked():
    h = pd.DataFrame({"Account": "A", "Period": pd.period_range("2026-01", periods=10, freq="M").astype(str),
                      "Amount": 100.0})
    results, scores, fc = benchmark(h)
    assert results.loc[0, "Winner"] == "Insufficient history" and fc.empty


def test_forecast_covers_next_horizon():
    history, _ = synthetic_data(per_kind=1)
    _, _, fc = benchmark(history, Settings(horizon=6))
    assert fc.groupby("Account").size().eq(6).all()
    assert fc["Period"].min() == "2027-01"


def test_bad_default_method():
    history, _ = synthetic_data(per_kind=1)
    with pytest.raises(ValueError):
        benchmark(history, Settings(default_method="Magic"))


def test_cli(tmp_path):
    assert main(["demo", "--out", str(tmp_path)]) == 0
    assert main(["run", "--history", str(tmp_path / "history.csv"), "--horizon", "6",
                 "--out", str(tmp_path / "o")]) == 0
    assert len(pd.read_csv(tmp_path / "o" / "winners.csv")) == 40
