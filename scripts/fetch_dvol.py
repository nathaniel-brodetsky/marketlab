#!/usr/bin/env python3
"""Download Deribit's volatility indices (DVOL: the 30-day implied volatility of BTC's and
ETH's options, a year, in %), hour by hour, from Deribit's public API (GET
/api/v2/public/get_volatility_index_data; no key, no account). Standard library only,
Python 3.9 or newer, any OS.

    python3 fetch_dvol.py --out binance-data --start 2021-03-01 --end 2023-12-31

Rows land in OUT/deribit/dvol/<CUR>-1h.csv (timestamp_ms, open, high, low, close: the candle
of the hour starting at timestamp_ms), merged with those there (an hour fetched again
replaces its row, others stay). --end is a day whose close is over: today's is refused,
its last hour not over yet. A span the API returns nothing for is a failure. Exit code 1
if anything failed.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://www.deribit.com"
COLUMNS = ("timestamp_ms", "open", "high", "low", "close")
UTC = dt.timezone.utc  # noqa: UP017  (dt.UTC needs Python 3.11)


def ms(day: dt.date) -> int:
    return int(dt.datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * 1000


def get(url: str, tries: int, timeout: float) -> dict:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "marketlab-fetch-dvol/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            if k == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(min(2**k, 30))
    raise RuntimeError(f"{url}: no tries")


def fetch(api: str, cur: str, start: int, end: int, tries: int, timeout: float) -> dict[int, list]:
    """The hours from `start` to `end`, paged back from the end by the API's continuation."""
    rows: dict[int, list] = {}
    hi = end
    while True:
        q = urllib.parse.urlencode({"currency": cur, "start_timestamp": start, "end_timestamp": hi,
                                    "resolution": "3600"})  # fmt: skip
        res = get(f"{api}/api/v2/public/get_volatility_index_data?{q}", tries, timeout)
        if "result" not in res:
            raise RuntimeError(f"{cur}: unexpected answer {str(res)[:200]}")
        before = len(rows)
        for t, o, h, lo, c in res["result"].get("data") or []:
            if start <= int(t) <= end:
                rows[int(t)] = [o, h, lo, c]
        cont = res["result"].get("continuation")
        if not cont or int(cont) <= start or len(rows) == before:
            return rows
        hi = int(cont)


def merge(f: Path, rows: dict[int, list]) -> int:
    old: dict[int, list] = {}
    if f.exists():
        with f.open(newline="") as fh:
            r = csv.reader(fh)
            if tuple(next(r, ())) != COLUMNS:
                raise SystemExit(f"{f}: not a file this script wrote (columns {COLUMNS})")
            old = {int(x[0]): x[1:] for x in r if x}
    old.update(rows)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part")
    with tmp.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        w.writerows([t, *old[t]] for t in sorted(old))
    tmp.replace(f)
    return len(old)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", default="binance-data", type=Path, help="default ./binance-data")
    p.add_argument("--start", required=True, type=dt.date.fromisoformat, help="YYYY-MM-DD")
    p.add_argument(
        "--end", required=True, type=dt.date.fromisoformat, help="YYYY-MM-DD, before today"
    )
    p.add_argument("--currencies", default="BTC,ETH")
    p.add_argument("--tries", default=5, type=int)
    p.add_argument("--timeout", default=30.0, type=float)
    p.add_argument("--api-url", default=API, help=argparse.SUPPRESS)
    p.add_argument("--today", type=dt.date.fromisoformat, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    today = a.today or dt.datetime.now(UTC).date()
    if a.end >= today:
        raise SystemExit(f"--end {a.end}: its close is not over yet (today is {today}, UTC)")
    if a.end < a.start:
        raise SystemExit(f"--end {a.end} is before --start {a.start}")
    start, end = ms(a.start), ms(a.end + dt.timedelta(days=1)) - 1
    failed = []
    for cur in a.currencies.split(","):
        try:
            rows = fetch(a.api_url.rstrip("/"), cur, start, end, a.tries, a.timeout)
        except (RuntimeError, OSError) as e:
            failed.append(f"{cur}: {e}")
            continue
        if not rows:
            failed.append(f"{cur}: nothing from {a.start} to {a.end}")
            continue
        f = a.out / "deribit" / "dvol" / f"{cur}-1h.csv"
        kept = merge(f, rows)
        print(f"{cur}: {len(rows)} hours {a.start} .. {a.end}, {kept} in all -> {f}")
    if failed:
        print("FAILED: " + "; ".join(failed), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
