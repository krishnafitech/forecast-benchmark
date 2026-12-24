"""Simple, explainable forecast methods. Each takes a 1-D history and a horizon."""
import numpy as np


def naive_last(y, h):
    return np.repeat(y[-1], h)


def trailing_3(y, h):
    return np.repeat(np.mean(y[-3:]), h)


def trailing_12(y, h):
    return np.repeat(np.mean(y[-12:]), h)


def seasonal_naive(y, h):
    if len(y) < 12:
        return None
    last_year = y[-12:]
    return np.array([last_year[i % 12] for i in range(h)])


def last_year_plus_growth(y, h):
    """Same month last year, scaled by the growth of the last 12 months over the 12 before."""
    if len(y) < 24:
        return None
    prior, recent = y[-24:-12].sum(), y[-12:].sum()
    g = recent / prior if prior > 0 else 1.0
    return np.array([y[-12 + (i % 12)] * g for i in range(h)])


def linear_trend(y, h):
    t = np.arange(len(y))
    b, a = np.polyfit(t, y, 1)
    return a + b * np.arange(len(y), len(y) + h)


def trend_seasonal(y, h):
    """Least squares on a time trend plus month-of-year dummies."""
    n = len(y)
    if n < 24:
        return None
    t = np.arange(n + h)
    x = np.column_stack([np.ones(n + h), t] + [(t % 12 == m).astype(float) for m in range(1, 12)])
    coef, *_ = np.linalg.lstsq(x[:n], y, rcond=None)
    return x[n:] @ coef


def holt(y, h):
    """Holt linear exponential smoothing with a small grid search on in-sample error."""
    best = None
    for alpha in (0.2, 0.4, 0.6, 0.8):
        for beta in (0.05, 0.1, 0.2):
            level, trend, sse = y[0], y[1] - y[0] if len(y) > 1 else 0.0, 0.0
            for v in y[1:]:
                pred = level + trend
                sse += (v - pred) ** 2
                new_level = alpha * v + (1 - alpha) * (level + trend)
                trend = beta * (new_level - level) + (1 - beta) * trend
                level = new_level
            if best is None or sse < best[0]:
                best = (sse, level, trend)
    _, level, trend = best
    return level + trend * np.arange(1, h + 1)


METHODS = {
    "Last value": naive_last,
    "Trailing 3-month average": trailing_3,
    "Trailing 12-month average": trailing_12,
    "Same month last year": seasonal_naive,
    "Last year plus growth": last_year_plus_growth,
    "Linear trend": linear_trend,
    "Trend plus seasonality": trend_seasonal,
    "Holt smoothing": holt,
}


def wape(actual, forecast):
    """Weighted absolute percentage error: sum |error| / sum |actual|."""
    denom = np.abs(actual).sum()
    if denom == 0:
        return np.nan
    return float(np.abs(actual - forecast).sum() / denom)
