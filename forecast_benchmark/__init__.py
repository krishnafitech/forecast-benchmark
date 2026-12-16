"""Forecast Benchmark: run several forecast methods on history and show which one wins per account."""
from .core import Settings, benchmark, summarize
from .methods import METHODS, wape

__all__ = ["METHODS", "Settings", "benchmark", "summarize", "wape"]
__version__ = "1.0.0"
