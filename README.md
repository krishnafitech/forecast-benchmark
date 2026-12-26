# Forecast Benchmark

In most planning models every account is forecast the same way, usually last year plus a percentage or a trailing average. A rent account, a seasonal revenue account and a lumpy quarterly account behave very differently, so one method is wrong for many of them.

Forecast Benchmark runs eight simple forecast methods on each account's history, picks the best one per account, and proves the pick on months it did not use to choose. It then shows how much better the pick is than the method the model uses today.

## Methods

- Last value
- Trailing 3-month average
- Trailing 12-month average
- Same month last year
- Last year plus growth (same month last year x growth of the last 12 months)
- Linear trend
- Trend plus seasonality (least squares on a trend and month-of-year)
- Holt smoothing (level and trend)

All methods are plain and explainable, so the result can be rebuilt as a planning model formula.

## How it picks

For each account, with a horizon h (12 months by default):

1. Fit every method on history up to the last 2h months. Score it on the next h months with WAPE (sum of absolute errors / sum of actuals).
2. Pick the method with the lowest score.
3. Refit the pick on everything before the last h months and score it on those last h months. These months were not used to choose. The default method is scored the same way.
4. Refit the pick on all history and forecast the next h months.

An account needs at least 2h + 3 months of history.

## Install

```
pip install -e .
```

## Run the demo

```
forecast-benchmark demo --out demo_data
```

The demo has 40 accounts with five behaviours: steady trend, seasonal, flat and noisy, step change and lumpy quarterly.

## Demo output

`docs/demo` holds the output of `forecast-benchmark demo --out docs/demo`: the synthetic input files, the reports, and `demo_output.txt` with what the command prints. All names and numbers are invented.

## Run on your file

```
forecast-benchmark run --history actuals.csv --horizon 12 --default "Last year plus growth" --out outputs
```

Input columns: `Account, Period, Amount`. Period is a month such as `2026-06`. Missing months inside an account's history count as zero.

`--default` is the method your model uses today. `forecast-benchmark methods` lists the names.

Output:

- `winners.csv`: per account, the winner, runner-up, validation WAPE, test WAPE, default test WAPE and gain
- `validation_scores.csv`: every method's validation WAPE per account
- `forecast.csv`: the next h months per account from the winning method
- `summary.md`: totals and wins by method

## Known limits

- Monthly data only.
- An account needs at least 2h + 3 months of history; shorter accounts are skipped.
- A method that wins on past months is not guaranteed to win next year. Re-run it each cycle.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest -q
```

## Notes

- Demo data is synthetic.
- A method that wins on history is not guaranteed to win next year. Re-run the benchmark each cycle.

## License

Copyright (c) 2026 krishnafitech. All rights reserved.

You may read this code and run it for your own learning and evaluation. You may not redistribute it, sell it or reuse it in other software without written permission. See [LICENSE](LICENSE).
