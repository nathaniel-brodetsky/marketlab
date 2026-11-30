"""Deribit's volatility index, DVOL: the 30-day implied volatility of BTC's and ETH's options, a
year, in %, read at each daily close.

`scripts/fetch_dvol.py` keeps it hour by hour in <root>/deribit/dvol/<CUR>-1h.csv
(timestamp_ms, open, high, low, close: the candle of the hour starting at timestamp_ms). A
day's value at its close is the close of its candle from 23:00 UTC, the one that ends at the
close; failing it, the last hour's of that day before. Nothing at or after the day after the
last date asked for is read, and no day after `xsection.DEV_END` unless `held_out`, as the
bars and the positioning files.
"""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

import numpy as np

from . import xsection as xs

CURRENCIES = ("BTC", "ETH")
HOUR_MS, DAY_MS = 3_600_000, 86_400_000


def path(root: str | Path, cur: str) -> Path:
    return Path(root) / "deribit" / "dvol" / f"{cur}-1h.csv"


def _ms(day: str) -> int:
    return (dt.date.fromisoformat(day) - dt.date(1970, 1, 1)).days * DAY_MS


def at_closes(root: str | Path, cur: str, dates: list[str], held_out: bool = False) -> np.ndarray:
    """DVOL at each of `dates`' closes, NaN where none of that day's hours is there."""
    if cur not in CURRENCIES:
        raise ValueError(f"DVOL is kept for {CURRENCIES}, not {cur!r}")
    if dates and dates[-1] > xs.DEV_END and not held_out:
        raise xs.HeldOut(f"{dates[-1]} is after {xs.DEV_END}: the years after it are held out")
    out = np.full(len(dates), np.nan)
    f = path(root, cur)
    if not dates or not f.exists():
        return out
    stop = _ms(dates[-1]) + DAY_MS  # the day after the last: nothing from it on
    hours: dict[int, float] = {}
    with f.open(newline="") as fh:
        for r in csv.DictReader(fh):
            t = int(r["timestamp_ms"])
            if t < stop:
                hours[t] = float(r["close"])
    for i, day in enumerate(dates):
        t0 = _ms(day)
        for h in range(23, -1, -1):  # the hour ending at the close, or the last one before
            v = hours.get(t0 + h * HOUR_MS)
            if v is not None:
                out[i] = v
                break
    return out
