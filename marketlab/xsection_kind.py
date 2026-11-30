"""Hypotheses of the `xsection` kind: a cross-sectional rule on Binance's USD-M perpetuals
on coins, a day at a time, as `marketlab.xsection` computes it, written down before its
held-out period is read.

The rule: each UTC day, the `top` perpetuals by mean quote volume over 30 days (among those
with a close on that day and 30 days before); long those strictly above the signal's
`1 - q` quantile, short those strictly below its `q` quantile, half the capital a side,
equal weights, rebalanced every `hold` days at the day's close; `round_trip_bp` on every
unit of weight traded, the funding paid or received in the P&L. It may be traded `hours`
after the close, held as `hold` staggered portfolios, and hold each position on isolated
margin of its own size (`isolated`, the maintenance rate: `xsection.Margin`) or sell it
once it has lost a given share of its weight (`stop`: `xsection.Stop`), split its
capital among several hours after the close (`split`), and hold its long half in every
other coin of the universe instead of the picked ones (`long: rest`), its shorts against the
rest of the universe.

`signal: trend` is a rule of another shape on the same data: a few named `coins`, each long
or short by the mean of its signs over `lookbacks` days (`marketlab.trend`), sized `whole`
or each `coin` to a volatility `target`, rebalanced every day; the universe only gives the
market its beta is reported against.

`signal: book` is a book of such rules, its `parts`: each a rule and its `weight`, its
share of the capital the weights' sum divides (they need not add to 1). Each part runs on
its own share as it would alone, its costs its own (what two parts trade in one coin the
same day is not netted: an upper bound), and the book's day is the parts' days weighted.
The parts trade at the same hour after the close, none split among hours, none a book.

The development run scores the primary and its variants on the development days: the
daily net, in bp of the capital, tested for a mean above zero with Newey-West errors and
adjusted with Benjamini-Hochberg over every hypothesis written; PBO over the variants by
month; the share of months up; and the deflated Sharpe ratio of the primary against the
`trials`, the rules looked at on these days before the hypothesis was written (a bar only
if `min_dsr` is given). Its beta to the universe (equal weights) is reported.

The held-out period is opened once, for the primary only: it is confirmed if its mean is
above zero at `alpha` (one test, written down before), it was up in at least
`min_positive_years` of its calendar years, and its beta to the universe is within
`max_abs_beta`. Nothing before `final` reads a day after `xsection.DEV_END`.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

from . import __version__
from . import experiment as ex
from . import implied as imp
from . import positioning as pos
from . import trend as tr
from . import xsection as xs
from .tradeflow import _dates
from .validation import metrics, multiple, pbo


@dataclass(frozen=True)
class Rule:
    signal: str
    hold: int  # days between rebalances
    top: int  # the universe's size
    q: float  # the share of the universe a side
    hours: int = 0  # traded this long after the daily close, from hourly bars
    staggered: bool = False  # held `hold` days as `hold` portfolios, one rebalanced a day
    # each position on isolated margin of its size, liquidated at this maintenance rate
    # (xsection.Margin), from hourly bars; None: on the whole capital, as a portfolio
    isolated: float | None = None
    # each position sold once it has lost this many times its weight (xsection.Stop)
    stop: float | None = None
    # the capital split evenly among these hours after the close, each traded as `hours`
    # is (which is then the first of them): no hour decides it, as no weekday a staggered rule
    split: tuple[int, ...] = ()
    # the long half: "picked", the coins above the 1 - q quantile; "rest", every coin of the
    # universe not shorted, equal weights (on the days the picked would have a coin a side)
    long: str = "picked"
    # signal "trend": the coins, the lookbacks whose signs it averages, how it is sized, the
    # volatility a coin is held to (sized "coin") and the days that volatility is taken over
    coins: tuple[str, ...] = ()
    lookbacks: tuple[int, ...] = ()
    size: str = "whole"
    target: float = 0.2
    window: int = 30
    # signal "book": its rules, each with its share of the capital (the shares add to 1)
    parts: tuple[tuple[Rule, float], ...] = ()
    # held to the options market's implied volatility: each day's positions scaled by
    # min(1, implied_target / DVOL of `implied` at the close before), the resizing paid
    implied: str | None = None
    implied_target: float = 0.0

    @property
    def name(self) -> str:
        if self.signal == "book":
            return "a book: " + "; ".join(f"{w:.0%} in {r.name}" for r, w in self.parts)
        late = f", traded {self.hours} h after the close" if self.hours else ""
        if self.signal == "trend":
            on = ", ".join(c.removesuffix("USDT") for c in self.coins)
            days = ", ".join(str(n) for n in self.lookbacks[:-1])
            days = f"{days} and {self.lookbacks[-1]}" if days else str(self.lookbacks[-1])
            sized = (f", each coin to {self.target:.0%} volatility over {self.window} days"
                     if self.size == "coin" else ", the whole capital")  # fmt: skip
            return f"trend on {on}, the sign of the last {days} days{sized}{late}"
        if self.split:
            at = ", ".join(str(h) for h in self.split[:-1]) + f" and {self.split[-1]}"
            late = f", its capital split evenly among {at} h after the close"
        tranches = f", as {self.hold} staggered portfolios" if self.staggered else ""
        margin = (f", each position on isolated margin (maintenance {self.isolated:.1%})"
                  if self.isolated is not None else "")  # fmt: skip
        stop = ""
        if self.stop is not None:
            lost = "its weight" if self.stop == 1 else f"{self.stop:g} times its weight"
            stop = f", each position sold once it has lost {lost}"
        side = (f"short {self.q:.0%} against the rest" if self.long == "rest"
                else f"{self.q:.0%} a side")  # fmt: skip
        scaled = (f", held to {self.implied}'s implied volatility (DVOL) against "
                  f"{self.implied_target:g}, never above its size" if self.implied
                  else "")  # fmt: skip
        return (f"{self.signal}, every {self.hold} days, top {self.top}, {side}"
                + tranches + late + margin + stop + scaled)  # fmt: skip


@dataclass(frozen=True)
class Spec:
    id: str
    name: str
    hypothesis: str
    first: str
    last: str
    holdout_first: str
    holdout_last: str
    primary: Rule
    variants: tuple[Rule, ...]  # the primary first
    trials: tuple[Rule, ...]  # looked at before the hypothesis was written, the primary in
    round_trip_bp: float
    nw_lags: int
    alpha: float
    max_pbo: float
    min_positive_months: float
    min_dsr: float | None  # None: reported, not a bar
    min_positive_years: int
    max_abs_beta: float
    path: Path = field(compare=False)

    @property
    def slug(self) -> str:
        return f"{self.id}-{self.name}"


def load_spec(path: str | Path) -> Spec:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise ex.ExperimentError(f"{path}: {e}") from e
    if not isinstance(raw, dict) or raw.get("kind") != "xsection":
        raise ex.ExperimentError(f"{path}: not an `xsection` hypothesis")
    known = {"id", "name", "kind", "hypothesis", "data", "rule", "costs", "variants", "trials",
             "protocol", "success"}  # fmt: skip
    if set(raw) - known:
        raise ex.ExperimentError(f"{path}: unknown keys {sorted(set(raw) - known)}")
    data, costs = ex._get(raw, "data", "top"), ex._get(raw, "costs", "top")
    proto, ok = raw.get("protocol", {}), raw.get("success", {})
    days = _dates(ex._get(data, "days", "data"), "data.days")
    held = _dates(ex._get(data, "holdout", "data"), "data.holdout")
    if not days or not held:
        raise ex.ExperimentError(f"{path}: data.days and data.holdout must not be empty")
    if days[-1] > xs.DEV_END or held[0] <= xs.DEV_END:
        raise ex.ExperimentError(
            f"{path}: the development days must end by {xs.DEV_END} and the held-out ones "
            f"begin after it: nothing else reads past it"
        )

    def book(d: dict, base: Rule | None) -> Rule:
        other = sorted(set(d) - {"signal", "parts"})
        if other:
            raise ex.ExperimentError(f"{path}: a book is its parts and nothing else, not "
                                     f"{', '.join(other)}")  # fmt: skip
        if "parts" not in d and base is not None and base.signal == "book":
            return base
        given = d.get("parts")
        if (not isinstance(given, list) or len(given) < 2
                or not all(isinstance(x, dict) for x in given)):  # fmt: skip
            raise ex.ExperimentError(f"{path}: a book's parts are a list of two or more rules, "
                                     f"each with its weight")  # fmt: skip
        parts = []
        for x in given:
            w = x.get("weight")
            if isinstance(w, bool) or not isinstance(w, int | float) or not w > 0:
                raise ex.ExperimentError(f"{path}: a part's weight is above 0, not {w!r}")
            r = rule({k: v for k, v in x.items() if k != "weight"}, None)
            if r.signal == "book":
                raise ex.ExperimentError(f"{path}: a book's part is not a book")
            parts.append((r, float(w)))
        if len({r for r, _ in parts}) != len(parts):
            raise ex.ExperimentError(f"{path}: a book's parts are different rules")
        if len({r.hours for r, _ in parts}) != 1 or any(r.split for r, _ in parts):
            raise ex.ExperimentError(f"{path}: a book's parts trade at the same hour after the "
                                     f"close, none split among hours")  # fmt: skip
        total = sum(w for _, w in parts)
        return Rule("book", 1, 50, 0.2, parts=tuple((r, w / total) for r, w in parts))

    def rule(d: dict, base: Rule | None) -> Rule:
        if d.get("signal", base.signal if base else None) == "book":
            return book(d, base)
        if "parts" in d:
            raise ex.ExperimentError(f"{path}: parts: for signal book only")

        def get(key: str, default=None):
            if key in d:
                return d[key]
            if base is not None:
                return getattr(base, key)
            if default is not None:
                return default
            return ex._get(d, key, "rule")

        stag = get("staggered", False)
        if not isinstance(stag, bool):
            raise ex.ExperimentError(f"{path}: staggered is true or false, not {stag!r}")
        # isolated: a maintenance rate, or null (in a variant: the primary's off)
        iso = d.get("isolated", base.isolated if base else None)
        if iso is not None and (isinstance(iso, bool) or not isinstance(iso, int | float)
                                or not 0 <= iso < 1):  # fmt: skip
            raise ex.ExperimentError(f"{path}: isolated is a maintenance rate from 0 to 1 "
                                     f"(0.05 for 5%), or null; not {iso!r}")  # fmt: skip
        # stop: the loss, in the position's weights, at which it is sold, or null
        cut = d.get("stop", base.stop if base else None)
        if cut is not None and (isinstance(cut, bool) or not isinstance(cut, int | float)
                                or not cut > 0):  # fmt: skip
            raise ex.ExperimentError(
                f"{path}: stop is a loss above 0, in the position's weights (1 for all of it),"
                f" or null; not {cut!r}")  # fmt: skip
        if iso is not None and cut is not None:
            raise ex.ExperimentError(f"{path}: isolated or stop, not both, in a rule")
        # split: two or more hours after the close, or null (in a variant: the primary's off)
        hrs = d.get("split", base.split if base else ())
        hrs = () if hrs is None else hrs
        if not isinstance(hrs, list | tuple) or (hrs and (
                len(hrs) < 2 or len(set(hrs)) != len(hrs)
                or not all(type(h) is int and 0 <= h < 24 for h in hrs))):  # fmt: skip
            raise ex.ExperimentError(
                f"{path}: split is a list of two or more different hours from 0 to 23 after the"
                f" close, or null; not {hrs!r}")  # fmt: skip
        if hrs and "hours" in d:
            raise ex.ExperimentError(f"{path}: split or hours, not both, in a rule")
        hrs = tuple(sorted(hrs))
        # long: the picked coins (as 011) or the rest of the universe
        side = d.get("long", base.long if base else "picked")
        if side not in xs.LONGS:
            raise ex.ExperimentError(f"{path}: long is one of {list(xs.LONGS)}, not {side!r}")
        signal = str(get("signal"))
        trended = {k: d.get(k, getattr(base, k) if base else None)
                   for k in ("coins", "lookbacks", "size", "target", "window")}  # fmt: skip
        if signal == "trend":
            coins, looks = trended["coins"], trended["lookbacks"]
            if (not isinstance(coins, list | tuple) or not coins
                    or not all(isinstance(c, str) and c for c in coins)
                    or len(set(coins)) != len(coins)):  # fmt: skip
                raise ex.ExperimentError(f"{path}: a trend's coins are a list of symbols, not "
                                         f"{coins!r}")  # fmt: skip
            if (not isinstance(looks, list | tuple) or not looks
                    or not all(type(n) is int and n > 0 for n in looks)
                    or len(set(looks)) != len(looks)):  # fmt: skip
                raise ex.ExperimentError(f"{path}: a trend's lookbacks are different whole days "
                                         f"above 0, not {looks!r}")  # fmt: skip
            size = trended["size"] or "whole"
            if size not in tr.SIZES:
                raise ex.ExperimentError(f"{path}: size is one of {list(tr.SIZES)}, not {size!r}")
            target = 0.2 if trended["target"] is None else trended["target"]
            window = 30 if trended["window"] is None else trended["window"]
            if (isinstance(target, bool) or not isinstance(target, int | float) or not target > 0
                    or type(window) is not int or window < 2):  # fmt: skip
                raise ex.ExperimentError(f"{path}: a trend's target is above 0 (0.2 for 20%) and "
                                         f"its window 2 days or more")  # fmt: skip
            if int(get("hold")) != 1 or stag or iso is not None or cut is not None or hrs \
                    or side != "picked":  # fmt: skip
                raise ex.ExperimentError(
                    f"{path}: a trend is held 1 day, not staggered, on no isolated margin, "
                    f"with no stop, no split and no long: rest")  # fmt: skip
            extra = (tuple(coins), tuple(sorted(looks)), size, float(target), window)
        else:
            given = [k for k in ("coins", "lookbacks", "size", "target", "window") if k in d]
            if given:
                raise ex.ExperimentError(f"{path}: {', '.join(given)}: for signal trend only")
            extra = ()
        # implied: a currency whose DVOL it is held to, or null (in a variant: the primary's off)
        cur = d.get("implied", base.implied if base else None)
        tgt = d.get("implied_target", base.implied_target if base and cur else None)
        if cur is not None:
            if cur not in imp.CURRENCIES:
                raise ex.ExperimentError(f"{path}: implied is one of {list(imp.CURRENCIES)} or "
                                         f"null, not {cur!r}")  # fmt: skip
            if isinstance(tgt, bool) or not isinstance(tgt, int | float) or not tgt > 0:
                raise ex.ExperimentError(f"{path}: implied_target is the DVOL it is held to, "
                                         f"above 0, not {tgt!r}")  # fmt: skip
            if signal == "trend":
                raise ex.ExperimentError(f"{path}: implied: for a cross-sectional rule only")
        elif "implied_target" in d:
            raise ex.ExperimentError(f"{path}: implied_target without implied")
        r = Rule(signal, int(get("hold")), int(get("top", 50)), float(get("q", 0.2)),
                 hrs[0] if hrs else int(get("hours", 0)), stag and int(get("hold")) > 1,
                 None if iso is None else float(iso),
                 None if cut is None else float(cut), hrs, side, *extra)  # fmt: skip
        if cur is not None:
            r = replace(r, implied=cur, implied_target=float(tgt))
        if r.signal not in (*xs.SIGNALS, *pos.SIGNALS, "trend"):
            raise ex.ExperimentError(f"{path}: signal {r.signal!r} is none of "
                                     f"{(*xs.SIGNALS, *pos.SIGNALS, 'trend')}")  # fmt: skip
        if r.hold < 1 or r.top < 10 or not 0 < r.q < 0.5 or not 0 <= r.hours < 24:
            raise ex.ExperimentError(
                f"{path}: {r.name}: hold at least 1 day, top at least 10, q between 0 and 0.5, "
                f"hours from 0 to 23"
            )
        return r

    primary = rule(ex._get(raw, "rule", "top"), None)
    variants = list(
        dict.fromkeys([primary, *(rule(v, primary) for v in raw.get("variants") or [])])
    )
    trials = list(dict.fromkeys([primary, *(rule(v, primary) for v in raw.get("trials") or [])]))
    spec = Spec(
        id=str(ex._get(raw, "id", "top")),
        name=str(ex._get(raw, "name", "top")),
        hypothesis=" ".join(str(ex._get(raw, "hypothesis", "top")).split()),
        first=days[0],
        last=days[-1],
        holdout_first=held[0],
        holdout_last=held[-1],
        primary=primary,
        variants=tuple(variants),
        trials=tuple(trials),
        round_trip_bp=float(ex._get(costs, "round_trip_bp", "costs")),
        nw_lags=int(proto.get("nw_lags", 10)),
        alpha=float(ok.get("alpha", 0.05)),
        max_pbo=float(ok.get("max_pbo", 0.5)),
        min_positive_months=float(ok.get("min_positive_months", 0.5)),
        min_dsr=float(ok["min_dsr"]) if ok.get("min_dsr") is not None else None,
        min_positive_years=int(ok.get("min_positive_years", 1)),
        max_abs_beta=float(ok.get("max_abs_beta", 1.0)),
        path=path,
    )
    if spec.round_trip_bp < 0:
        raise ex.ExperimentError(f"{path}: costs must not be negative")
    return spec


# --- a rule's days ---------------------------------------------------------------------------


@dataclass
class Days:
    """A rule over a period: each day's net and the market's, as fractions of the capital."""

    dates: list[str]
    net: np.ndarray
    gross: np.ndarray
    market: np.ndarray
    names: float  # positions a side, on average
    priced: float  # the share of the positions with a return: a bar at both ends of the day


#: the least share of the held-out universe's coin-days with an hour bar at both ends for
#: a rule traded hours after the close; below it, nothing is computed
MIN_PRICED = 0.98


def _returns(p: xs.Panel, rule: Rule, cache: dict, root: str | Path | None,
             held_out: bool) -> tuple[np.ndarray, xs.Margin | None]:  # fmt: skip
    """A rule's daily returns, and its margin if it holds each position on isolated margin:
    at the close from the daily bars; from the hour bars under `root` for a rule traded hours
    after the close or on margin. `cache` keeps them for the rules that share them."""
    if rule.hours == 0 and rule.isolated is None:
        if "r0" not in cache:
            cache["r0"] = xs.daily_returns(p)
        return cache["r0"], None
    key = ("lag", rule.hours)
    if key not in cache:
        cache[key] = xs.lagged(p, root, [rule.hours], held_out)[rule.hours]
    lag = cache[key]
    margin = None
    if rule.isolated is not None:
        margin = xs.Margin(lag.up, lag.down, rule.isolated)
    return lag.r, margin


def follow(p: xs.Panel, rule: Rule, first: str, cost_bp: float, cache: dict,
           root: str | Path | None = None, held_out: bool = False) -> Days:  # fmt: skip
    """The rule from `first` to the panel's last day; `cache` keeps what rules share. A rule
    traded hours after the close, or on isolated margin, reads the hour bars under `root`; a
    rule split among hours is the mean of itself traded at each of them; a book, its parts'
    days weighted by their shares of the capital."""
    if rule.signal == "book":
        parts = [(follow(p, r, first, cost_bp, cache, root, held_out), w) for r, w in rule.parts]
        priced = float(np.min([d.priced for d, _ in parts]))  # the least priced part's
        return Days(parts[0][0].dates, sum(w * d.net for d, w in parts),
                    sum(w * d.gross for d, w in parts), sum(w * d.market for d, w in parts),
                    sum(d.names for d, _ in parts), priced)  # fmt: skip
    if rule.top not in cache:
        cache[rule.top] = xs.universe(p, rule.top)
    if rule.signal == "trend":
        return _follow_trend(p, rule, p.dates.index(first), cost_bp, cache, root, held_out)
    if "x" not in cache:
        cache["x"] = xs.signals(p)
    if rule.signal in pos.SIGNALS and rule.signal not in cache["x"]:
        if root is None:
            raise ex.ExperimentError(f"{rule.name}: positioning is read from a data root")
        cache["x"].update(pos.signals(root, p, held_out))  # the archive's, not the live ones
    stop = xs.Stop(rule.stop) if rule.stop is not None else None
    inu, x = cache[rule.top], cache["x"][rule.signal]
    start = p.dates.index(first)
    held, _, _, _ = xs.holdings(x, inu, start, rule.hold, rule.q, rule.staggered, rule.long)
    on = held[start:] != 0
    hours = rule.split or (rule.hours,)
    pnl, gross, mkt, priced = 0.0, 0.0, 0.0, 0.0
    for h in hours:  # each hour a share of the capital, its positions on their own
        r, margin = _returns(p, replace(rule, hours=h, split=()), cache, root, held_out)
        pnl_h, _, names = xs.portfolio(x, inu, r, start, rule.hold, rule.q, cost_bp,
                                       rule.staggered, margin, stop, rule.long)  # fmt: skip
        gross_h, _, _ = xs.portfolio(x, inu, r, start, rule.hold, rule.q, 0.0, rule.staggered,
                                     margin, stop, rule.long)  # fmt: skip
        pnl, gross = pnl + pnl_h / len(hours), gross + gross_h / len(hours)
        mkt = mkt + xs.market(inu, r, start) / len(hours)
        priced += float(np.isfinite(r[start:])[on].mean()) if on.any() else float("nan")
    if rule.implied:
        s = scale(p, rule, start, cache, root, held_out)
        resize = np.abs(s - _lag1(s)) * np.abs(held).sum(axis=1) * cost_bp / 2 / 1e4
        pnl, gross = s * pnl - resize, s * gross
    return Days(p.dates[start:], pnl[start:], gross[start:], mkt[start:],
                float(np.mean(names)) if names else float("nan"), priced / len(hours))  # fmt: skip


def _lag1(s: np.ndarray) -> np.ndarray:
    return np.concatenate([[1.0], s[:-1]])


def scale(p: xs.Panel, rule: Rule, start: int, cache: dict, root: str | Path | None,
          held_out: bool) -> np.ndarray:  # fmt: skip
    """Each day's size for a rule held to an implied volatility: min(1, its target / DVOL at
    the close before, when the day's positions were decided); 1 before `start`. A close
    without DVOL is refused, not guessed."""
    if root is None:
        raise ex.ExperimentError(f"{rule.name}: DVOL is read from a data root")
    key = ("dvol", rule.implied)
    if key not in cache:
        cache[key] = imp.at_closes(root, rule.implied, p.dates, held_out)
    before = np.concatenate([[np.nan], cache[key][:-1]])  # the close before each day
    s = np.ones(len(p.dates))
    gap = ~np.isfinite(before[start:])
    if gap.any():
        first = p.dates[start + int(np.argmax(gap)) - 1]
        raise ex.ExperimentError(
            f"{rule.name}: no {rule.implied} DVOL at {int(gap.sum())} closes, from {first}: "
            f"scripts/fetch_dvol.py; nothing was computed or recorded")  # fmt: skip
    s[start:] = np.minimum(1.0, rule.implied_target / before[start:])
    return s


def _follow_trend(p: xs.Panel, rule: Rule, start: int, cost_bp: float, cache: dict,
                  root: str | Path | None, held_out: bool) -> Days:  # fmt: skip
    """A trend rule: its weights each day (`marketlab.trend`) at the returns of its hour."""
    key = ("trend", rule.coins, rule.lookbacks, rule.size, rule.target, rule.window, start)
    if key not in cache:
        try:
            cache[key] = tr.holdings(p, rule.coins, rule.lookbacks, rule.size, rule.target,
                                     rule.window, start)  # fmt: skip
        except ValueError as e:
            raise ex.ExperimentError(f"{rule.name}: {e}") from None
    held, traded = cache[key]
    r, _ = _returns(p, rule, cache, root, held_out)
    gross = (held * np.nan_to_num(r)).sum(axis=1)
    pnl = gross - traded * cost_bp / 2 / 1e4
    on = held[start:] != 0
    priced = float(np.isfinite(r[start:])[on].mean()) if on.any() else float("nan")
    return Days(p.dates[start:], pnl[start:], gross[start:],
                xs.market(cache[rule.top], r, start)[start:],
                float(on.sum(axis=1).mean()) if on.size else float("nan"), priced)  # fmt: skip


def leaves(rule: Rule) -> list[Rule]:
    """A book's parts, or the rule itself."""
    return [r for r, _ in rule.parts] if rule.signal == "book" else [rule]


def history(rules) -> int:
    """The days before a period's first a trend among `rules` (or in a book of them) needs
    bars for: its longest lookback and its volatility's window, with some to spare; 0
    without a trend."""
    rules = [r for rule in rules for r in leaves(rule)]
    return max((max(r.lookbacks) + r.window + 10 for r in rules if r.signal == "trend"),
               default=0)  # fmt: skip


def score(d: Days, lags: int) -> dict:
    """The daily net in bp: its mean tested above zero (Newey-West), a year, Sharpe from
    months, drawdown, months and years up, beta to the market."""
    x = d.net * 1e4
    n = len(x)
    se = metrics.newey_west_se(x, lags) if n > 2 else float("nan")
    mean = float(x.mean()) if n else float("nan")
    month = np.array([s[:7] for s in d.dates])
    months = np.array([x[month == m].sum() for m in dict.fromkeys(month)])
    year = np.array([s[:4] for s in d.dates])
    years = {y: float(x[year == y].sum() / 100) for y in dict.fromkeys(year)}
    cum = np.cumsum(x)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    return {
        "days": n,
        "mean_bp": ex._f(mean),
        "se": ex._f(se),
        "p": ex._f(stats.norm.sf(mean / se)) if se > 0 else None,
        "annual_pct": ex._f(mean * 365 / 100),
        "gross_pct": ex._f(d.gross.mean() * 365 * 100) if n else None,
        "sharpe_months": ex._f(xs._sharpe(months)),
        "max_drawdown_pct": ex._f((peak - cum).max() / 100) if n else None,
        "positive_months": ex._f((months > 0).mean()) if len(months) else None,
        "beta": ex._f(xs.slope(d.gross[1:], d.market[1:])),
        "names_side": ex._f(d.names),
        "priced": ex._f(d.priced),
        "by_year_pct": years,
    }


def deflated(d: Days, trials: list[Days]) -> float:
    """The primary's deflated Sharpe ratio, daily, against the trials' daily Sharpe ratios."""
    sr = [t.net.mean() / t.net.std(ddof=1) for t in trials if t.net.std(ddof=1) > 0]
    x = d.net
    if len(x) < 3 or not x.std(ddof=1) > 0 or len(sr) < 1:
        return float("nan")
    return multiple.deflated_sharpe(
        float(x.mean() / x.std(ddof=1)), len(x), float(stats.skew(x)),
        float(stats.kurtosis(x, fisher=False)), float(np.var(sr, ddof=1)) if len(sr) > 1 else 0.0,
        len(sr),
    )  # fmt: skip


# --- the development run -----------------------------------------------------------------


@dataclass
class Report:
    spec: Spec
    provenance: ex.Provenance
    perpetuals: int
    table: list[dict]  # every variant, the primary first
    trials: list[dict]  # rule and Sharpe from months
    dsr: float
    by_month: list[dict]  # the primary's
    pbo: pbo.PBO | None
    p_bh: float
    verdict: str
    reasons: list[str]

    def to_json(self) -> dict:
        s = self.spec
        primary = self.table[0] if self.table else {}
        return {
            "id": s.id,
            "name": s.name,
            "kind": "xsection",
            "hypothesis": s.hypothesis,
            "spec": s.path.name,
            "spec_commit": self.provenance.spec_commit,
            "head": self.provenance.head,
            "dirty": self.provenance.dirty,
            "tools": self.provenance.tools,
            "marketlab": __version__,
            "run_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "data": {
                "days": [s.first, s.last],
                "holdout": [s.holdout_first, s.holdout_last],
                "perpetuals": self.perpetuals,
            },
            "costs": {"round_trip_bp": s.round_trip_bp},
            "primary": s.primary.name,
            "table": self.table,
            "trials": self.trials,
            "dsr": ex._f(self.dsr),
            "by_month": self.by_month,
            "pbo": self.pbo.__dict__ if self.pbo else None,
            "p_raw": primary.get("p"),
            "p_bh": ex._f(self.p_bh),
            "verdict": self.verdict,
            "reasons": self.reasons,
        }


def _finish(report: Report, results: Path) -> Report:
    results.mkdir(parents=True, exist_ok=True)
    (results / f"{report.spec.slug}.json").write_text(json.dumps(report.to_json(), indent=1) + "\n")
    return report


def run(spec: Spec, root: str | Path, results: Path, prov: ex.Provenance | None = None) -> Report:
    prov = prov or ex.provenance(spec.path)
    back = history([*spec.variants, *spec.trials])
    p = xs.load(root, (dt.date.fromisoformat(spec.first) - dt.timedelta(days=back)).isoformat(),
                spec.last)  # fmt: skip
    if not p.symbols:
        why = f"no daily bars under {root}/um/klines1d"
        report = Report(spec, prov, 0, [], [], float("nan"), [], None, float("nan"),
                        "insufficient data", [why])  # fmt: skip
        return _finish(report, results)
    cache: dict = {}
    runs = {r: follow(p, r, spec.first, spec.round_trip_bp, cache, root) for r in
            dict.fromkeys([*spec.variants, *spec.trials])}  # fmt: skip
    if not any(np.any(d.net != 0) for d in runs.values()):
        report = Report(spec, prov, len(p.symbols), [], [], float("nan"), [], None, float("nan"),
                        "insufficient data", ["no position on any day"])  # fmt: skip
        return _finish(report, results)
    table = [{"rule": r.name, "signal": r.signal, "hold": r.hold, "top": r.top, "q": r.q,
              **score(runs[r], spec.nw_lags)} for r in spec.variants]  # fmt: skip
    trials = [{"rule": r.name, "sharpe_months": score(runs[r], spec.nw_lags)["sharpe_months"]}
              for r in spec.trials]  # fmt: skip
    dsr = deflated(runs[spec.primary], [runs[r] for r in spec.trials])
    d = runs[spec.primary]
    month = np.array([s[:7] for s in d.dates])
    by_month = [{"month": m, "net_bp": float(d.net[month == m].sum() * 1e4)}
                for m in dict.fromkeys(month)]  # fmt: skip
    result_pbo = None
    if len(spec.variants) > 1:
        perf = np.stack([[runs[r].net[month == m].mean() for m in dict.fromkeys(month)]
                         for r in spec.variants], axis=1)  # fmt: skip
        result_pbo = pbo.pbo(perf, groups=16)
    primary = table[0]
    p_bh = ex._bh_with_registry(results, spec, primary["p"] if primary["p"] is not None else 1.0)
    reasons = []
    if not (primary["mean_bp"] or 0) > 0:
        reasons.append(f"mean {primary['mean_bp']} bp a day is not above zero")
    if not p_bh < spec.alpha:
        reasons.append(f"p after Benjamini-Hochberg {p_bh:.3g} is not below {spec.alpha}")
    if result_pbo is not None and not result_pbo.pbo <= spec.max_pbo:
        reasons.append(f"PBO {result_pbo.pbo:.2f} over the variants is above {spec.max_pbo}")
    if not (primary["positive_months"] or 0) >= spec.min_positive_months:
        reasons.append(f"up in {primary['positive_months']:.0%} of months, the hypothesis asks "
                       f"for {spec.min_positive_months:.0%}")  # fmt: skip
    if spec.min_dsr is not None and not dsr >= spec.min_dsr:
        reasons.append(f"deflated Sharpe ratio {dsr:.2f} against {len(spec.trials)} trials is "
                       f"below {spec.min_dsr}")  # fmt: skip
    report = Report(spec, prov, len(p.symbols), table, trials, dsr, by_month, result_pbo, p_bh,
                    "failed" if reasons else "passed", reasons)  # fmt: skip
    return _finish(report, results)


# --- the held-out period -------------------------------------------------------------------


def final(spec: Spec, root: str | Path, results: Path, prov: ex.Provenance | None = None) -> dict:
    """The primary rule over the held-out period, once. A second call is refused."""
    out = results / f"{spec.slug}.holdout.json"
    if out.exists():
        raise ex.ExperimentError(f"the held-out days of {spec.slug} were opened already ({out})")
    if not (results / f"{spec.slug}.json").exists():
        raise ex.ExperimentError(f"run {spec.slug} on the development days first")
    prov = prov or ex.provenance(spec.path)
    back = history([spec.primary])  # a trend's lookbacks reach into the days before
    first = (dt.date.fromisoformat(spec.holdout_first) - dt.timedelta(days=back)).isoformat()
    p = xs.load(root, first, spec.holdout_last, held_out=True)
    if not p.symbols or not np.isfinite(p.close[p.dates.index(spec.holdout_first) :]).any():
        raise ex.ExperimentError("no daily bars in the held-out period")
    cache: dict = {}
    # the hour bars there first, at every hour each of its rules (a book's parts) trades at,
    # or nothing is computed
    for rule in leaves(spec.primary):
        margined = rule.isolated is not None
        for h in [h for h in rule.split or (rule.hours,) if h or margined]:
            start = p.dates.index(spec.holdout_first)
            inu = cache[rule.top] = xs.universe(p, rule.top)
            if ("lag", h) not in cache:
                cache[("lag", h)] = xs.lagged(p, root, [h], held_out=True)[h]
            lag = cache[("lag", h)]
            need = inu[start:-1]
            if rule.signal == "trend":  # its coins, every day
                need = np.isin(np.array(p.symbols), rule.coins)[None, :].repeat(len(need), 0)
            got = lag.priced[start:-1] & lag.priced[start + 1 :]
            share = float(got[need].mean()) if need.any() else 0.0
            if share < MIN_PRICED:
                short = (need & ~got).sum(axis=0)
                names = [p.symbols[j] for j in np.argsort(-short, kind="stable") if short[j]]
                raise ex.ExperimentError(
                    f"hour bars at both ends for {share:.1%} of the held-out universe's "
                    f"coin-days traded {h} h after the close (at least {MIN_PRICED:.0%} asked): "
                    f"fetch them with scripts/fetch_hourly.py for {', '.join(names)}; nothing "
                    f"was computed or recorded"
                )
    d = follow(p, spec.primary, spec.holdout_first, spec.round_trip_bp, cache, root, True)
    s = score(d, spec.nw_lags)
    up = sum(v > 0 for v in s["by_year_pct"].values())
    beta = s["beta"] if s["beta"] is not None else float("nan")
    reasons = []
    if not ((s["mean_bp"] or 0) > 0 and s["p"] is not None and s["p"] < spec.alpha):
        reasons.append(f"mean {s['mean_bp']} bp a day, p {s['p']}: not above zero at {spec.alpha}")
    if up < spec.min_positive_years:
        reasons.append(f"up in {up} of its {len(s['by_year_pct'])} years, the hypothesis asks "
                       f"for {spec.min_positive_years}")  # fmt: skip
    if not abs(beta) <= spec.max_abs_beta:
        reasons.append(f"beta to the universe {beta:.2f} is beyond {spec.max_abs_beta}")
    month = np.array([x[:7] for x in d.dates])
    record = {
        "id": spec.id,
        "name": spec.name,
        "spec_commit": prov.spec_commit,
        "head": prov.head,
        "dirty": prov.dirty,
        "tools": prov.tools,
        "opened_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "period": [spec.holdout_first, spec.holdout_last],
        "rule": spec.primary.name,
        "perpetuals": len(p.symbols),
        "summary": s,
        "confirmed": not reasons,
        "reasons": reasons,
        "by_month": [
            {"month": m, "net_bp": float(d.net[month == m].sum() * 1e4)}
            for m in dict.fromkeys(month)
        ],
    }
    results.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n")
    return record
