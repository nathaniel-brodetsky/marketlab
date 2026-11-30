"""Deribit's implied volatility (DVOL): its value at a close, nothing held out read on the
development days and nothing after the last day asked for; a rule held to it, decided from the
close before, its resizing paid, a close without it refused; in the held-out run and the
shadow; its download, paged and merged; the committed 021."""

import csv
import datetime as dt
import http.server
import importlib.util
import json
import threading
import types
import urllib.parse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_positioning import SPEC, planted_crowd
from test_tradeflow import PROV
from test_xsection_kind import spec_file

from marketlab import experiment as ex
from marketlab import implied as imp
from marketlab import positioning as pos
from marketlab import shadow
from marketlab import xsection as xs
from marketlab import xsection_kind as xk

ROOT = Path(__file__).resolve().parents[1]
H = 3_600_000


def ms(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.UTC).timestamp()) * 1000


def put(root, cur: str, rows: list[tuple[int, object]]) -> None:
    f = imp.path(root, cur)
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("timestamp_ms", "open", "high", "low", "close"))
        for t, v in rows:
            w.writerow([t, 1, 1, 1, v])


def dvol(root, first="2023-06-01", days=260, seed=7) -> dict[str, float]:
    """An hour's DVOL a random walk between 30 and 120; its value at each close, by day."""
    rng = np.random.default_rng(seed)
    t0, v, rows, at = ms(first), 60.0, [], {}
    for h in range(days * 24):
        v = float(np.clip(v + rng.normal(0, 1.5), 30, 120))
        rows.append((t0 + h * H, round(v, 4)))
        if h % 24 == 23:
            at[(dt.date.fromisoformat(first) + dt.timedelta(days=h // 24)).isoformat()] = round(
                v, 4
            )
    put(root, "BTC", rows)
    return at


def test_a_close_s_dvol_and_what_is_read(tmp_path):
    t = ms("2023-12-30")
    rows = [(t + h * H, float(h)) for h in range(24)]  # the 30th: every hour
    rows += [(t + (24 + h) * H, 100.0 + h) for h in range(10)]  # the 31st: to 09:00
    rows += [(ms("2024-01-01") + 23 * H, 999.0), (ms("2024-01-02"), "nonsense")]
    put(tmp_path, "BTC", rows)
    got = imp.at_closes(tmp_path, "BTC", ["2023-12-29", "2023-12-30", "2023-12-31"])
    assert np.isnan(got[0]) and got[1] == 23.0 and got[2] == 109.0  # its last hour, or the latest
    with pytest.raises(xs.HeldOut):
        imp.at_closes(tmp_path, "BTC", ["2023-12-31", "2024-01-01"])
    # held out: read; nothing from the day after the last asked for (its row is nonsense)
    assert list(imp.at_closes(tmp_path, "BTC", ["2024-01-01"], held_out=True)) == [999.0]
    with pytest.raises(ValueError, match="could not convert"):
        imp.at_closes(tmp_path, "BTC", ["2024-01-02"], held_out=True)
    with pytest.raises(ValueError, match="DVOL is kept for"):
        imp.at_closes(tmp_path, "XRP", ["2023-12-30"])
    assert np.isnan(imp.at_closes(tmp_path, "ETH", ["2023-12-30"])).all()  # no file: nothing


HELD = SPEC.replace("rule: {signal: crowd, hold: 7, staggered: true, top: 12, q: 0.2}",
                    "rule: {signal: crowd, hold: 7, staggered: true, top: 12, q: 0.2, implied: BTC,"
                    " implied_target: 60}").replace(
    "trials:\n  - {hold: 1}", "trials:\n  - {hold: 1}\n  - {implied: null}")  # fmt: skip


def test_a_rule_held_to_dvol(tmp_path):
    root = tmp_path / "d"
    planted_crowd(root)
    at = dvol(root)
    spec = xk.load_spec(spec_file(tmp_path, HELD, name="041-planted-crowd.yaml"))
    plain = replace(spec.primary, implied=None, implied_target=0.0)
    assert (spec.primary.implied, spec.primary.implied_target) == ("BTC", 60.0)
    assert spec.primary.name.endswith(", held to BTC's implied volatility (DVOL) against 60, never "
                                      "above its size")  # fmt: skip
    assert all(v.implied == "BTC" and v.implied_target == 60.0 for v in spec.variants)
    assert plain in spec.trials and plain.name == spec.primary.name.split(", held to")[0]
    for old, new, why in (
        ("implied: BTC", "implied: XRP", "implied is one of"),
        ("implied_target: 60", "implied_target: 0", "implied_target is the DVOL"),
        ("implied_target: 60", "implied_target: true", "implied_target is the DVOL"),
        ("implied: BTC,", "implied: null,", "implied_target without implied"),
    ):
        with pytest.raises(ex.ExperimentError, match=why):
            xk.load_spec(spec_file(tmp_path, HELD.replace(old, new), name="041-planted-crowd.yaml"))
    trend = ("rule: {signal: trend, coins: [C00USDT], lookbacks: [20], hold: 1, top: 12, "
             "implied: BTC, implied_target: 60}")  # fmt: skip
    with pytest.raises(ex.ExperimentError, match="for a cross-sectional rule only"):
        crowd = "rule: {signal: crowd, hold: 7, staggered: true, top: 12, q: 0.2}"
        text = SPEC.replace(crowd, trend)
        text = text.replace("variants:\n  - {hold: 1}\n  - {q: 0.1}\n", "")
        xk.load_spec(spec_file(tmp_path, text, name="041-planted-crowd.yaml"))

    # followed: each day's positions scaled by min(1, 60 / DVOL at the close before), the
    # resizing paid on the positions' gross weight
    p = xs.load(root, spec.first, spec.last)
    start = p.dates.index(spec.first)
    got = xk.follow(p, spec.primary, spec.first, 9.0, {}, root)
    base = xk.follow(p, plain, spec.first, 9.0, {}, root)
    before = np.array([at[p.dates[i - 1]] for i in range(start, len(p.dates))])
    s = np.minimum(1.0, 60.0 / before)
    held = xs.holdings(pos.signals(root, p)["crowd"], xs.universe(p, 12), start, 7, 0.2, True)[0][
        start:
    ]
    resize = np.abs(s - np.concatenate([[1.0], s[:-1]])) * np.abs(held).sum(axis=1) * 9.0 / 2 / 1e4
    assert np.allclose(got.net, s * base.net - resize, rtol=0, atol=1e-15)
    assert np.allclose(got.gross, s * base.gross, rtol=0, atol=1e-15)
    assert (s < 1).any() and (s == 1).any() and resize.sum() > 0
    # a close's DVOL decides the day after it, not its own
    i = len(p.dates) - 3
    rows = list(csv.reader(imp.path(root, "BTC").open()))
    at_close = ms(p.dates[i]) + 23 * H
    rows = [
        r if r[0] != str(at_close) else [r[0], 1, 1, 1, 200.0] for r in rows
    ]  # out of its range
    with imp.path(root, "BTC").open("w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    moved = xk.follow(p, spec.primary, spec.first, 9.0, {}, root)
    k = i - start
    assert np.allclose(moved.net[: k + 1], got.net[: k + 1], rtol=0, atol=1e-15)
    assert not np.isclose(moved.net[k + 1], got.net[k + 1])
    cache: dict = {}
    xk.follow(p, plain, spec.first, 9.0, cache, root)  # the crowd read; DVOL not
    with pytest.raises(ex.ExperimentError, match="DVOL is read from a data root"):
        xk.follow(p, spec.primary, spec.first, 9.0, cache)
    # a close without DVOL: refused, not guessed
    day = ms(p.dates[i])
    gone = [r for r in rows if r[0] == "timestamp_ms" or not day <= int(r[0]) < day + 24 * H]
    with imp.path(root, "BTC").open("w", newline="") as fh:
        csv.writer(fh).writerows(gone)
    with pytest.raises(ex.ExperimentError, match=f"no BTC DVOL at 1 closes, from {p.dates[i]}"):
        xk.follow(p, spec.primary, spec.first, 9.0, {}, root)


def test_held_to_dvol_in_the_runs_and_the_shadow(tmp_path):
    root = tmp_path / "d"
    planted_crowd(root)
    at = dvol(root)
    spec = xk.load_spec(spec_file(tmp_path, HELD, name="041-planted-crowd.yaml"))
    # the development run reads no held-out hour: those rows nonsense, it runs
    rows = list(csv.reader(imp.path(root, "BTC").open()))
    good = [list(r) for r in rows]
    bad = [
        r if r[0] == "timestamp_ms" or int(r[0]) < ms("2024-01-01") else [r[0], 1, 1, 1, "x"]
        for r in rows
    ]
    with imp.path(root, "BTC").open("w", newline="") as fh:
        csv.writer(fh).writerows(bad)
    report = xk.run(spec, root, tmp_path / "results", prov=PROV)
    assert report.table and report.table[0]["rule"] == spec.primary.name
    with imp.path(root, "BTC").open("w", newline="") as fh:
        csv.writer(fh).writerows(good)
    # opened once: as a run over all the days holds them
    rec = xk.final(spec, root, tmp_path / "results", prov=PROV)
    every = xs.load(root, "2023-06-01", spec.holdout_last, held_out=True)
    whole = xk.follow(every, spec.primary, spec.holdout_first, 9.0, {}, root, held_out=True)
    assert rec["summary"]["mean_bp"] == pytest.approx(whole.net.mean() * 1e4, abs=1e-9)
    # the shadow: the rule's weights at a close, scaled by that close's DVOL
    close = max((c for c in at if "2024-01-10" <= c <= "2024-02-10"), key=lambda c: at[c])
    d = shadow.decide(root, spec, close, today="2026-11-30")
    plain = shadow.decide(root, replace(spec, primary=replace(spec.primary, implied=None)), close,
                          today="2026-11-30")  # fmt: skip
    k = min(1.0, 60.0 / at[close])
    assert k < 1
    assert d.weights == pytest.approx({s: w * k for s, w in plain.weights.items()})
    assert plain.weights and set(d.weights) == set(plain.weights)
    gone = [
        r
        for r in good
        if r[0] == "timestamp_ms" or not (ms(close) <= int(r[0]) < ms(close) + 24 * H)
    ]
    with imp.path(root, "BTC").open("w", newline="") as fh:
        csv.writer(fh).writerows(gone)
    with pytest.raises(shadow.NotReady, match=f"no BTC DVOL at the close of {close}"):
        shadow.decide(root, spec, close, today="2026-11-30")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


fd = _load("fetch_dvol")


@pytest.fixture
def deribit(monkeypatch):
    for k in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(k, "*")
    state = types.SimpleNamespace(value=50.0, calls=0)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = dict(urllib.parse.parse_qsl(u.query))
            state.calls += 1
            lo, hi = int(q["start_timestamp"]), int(q["end_timestamp"])
            hours = [t for t in range(lo - lo % H, hi + 1, H) if lo <= t <= hi]
            page = hours[-100:]  # the last 100 hours of the span, the rest by continuation
            body = json.dumps({"jsonrpc": "2.0", "result": {
                "data": [[t, 1, 1, 1, state.value] for t in page] if q["currency"] == "BTC" else [],
                "continuation": page[0] - 1 if len(hours) > 100 else None}}).encode()  # fmt: skip
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{srv.server_port}"
    yield state
    srv.shutdown()


def test_dvol_fetched_paged_and_merged(deribit, tmp_path, capsys):
    args = ["--out", str(tmp_path), "--api-url", deribit.url, "--currencies", "BTC", "--tries", "1",
            "--today", "2023-01-20"]  # fmt: skip
    assert fd.main([*args, "--start", "2023-01-01", "--end", "2023-01-10"]) == 0
    rows = list(csv.reader(imp.path(tmp_path, "BTC").open()))
    assert rows[0] == list(fd.COLUMNS) and len(rows) == 1 + 240 and deribit.calls == 3
    assert int(rows[1][0]) == ms("2023-01-01") and int(rows[-1][0]) == ms("2023-01-10") + 23 * H
    # the last days again, at another value: those replaced, the days before kept
    deribit.value = 70.0
    assert fd.main([*args, "--start", "2023-01-09", "--end", "2023-01-10"]) == 0
    rows = list(csv.reader(imp.path(tmp_path, "BTC").open()))
    assert len(rows) == 1 + 240
    assert {r[4] for r in rows[1:] if int(r[0]) < ms("2023-01-09")} == {"50.0"}
    assert {r[4] for r in rows[1:] if int(r[0]) >= ms("2023-01-09")} == {"70.0"}
    assert "240 in all" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="its close is not over yet"):
        fd.main([*args, "--start", "2023-01-19", "--end", "2023-01-20"])
    assert (
        fd.main([*args, "--start", "2023-01-01", "--end", "2023-01-02", "--currencies", "ETH"]) == 1
    )
    assert "ETH: nothing from 2023-01-01 to 2023-01-02" in capsys.readouterr().err


def test_the_committed_crowd_held_to_dvol_loads():
    root = ROOT / "experiments"
    spec = xk.load_spec(root / "021-xsection-crowd-dvol-forward.yaml")
    nineteen = xk.load_spec(root / "019-xsection-crowd-forward.yaml")
    assert spec.primary == replace(nineteen.primary, implied="BTC", implied_target=60.54)
    assert [(v.hold, v.q, v.top) for v in spec.variants] == [
        (7, 0.2, 50), (1, 0.2, 50), (7, 0.1, 50), (7, 0.2, 30)]  # fmt: skip
    assert all(v.implied == "BTC" and v.implied_target == 60.54 for v in spec.variants)
    assert spec.trials == (spec.primary, replace(spec.primary, implied="ETH", implied_target=68.73),
                           nineteen.primary)  # fmt: skip
    assert (spec.first, spec.last) == (nineteen.first, nineteen.last)
    assert (spec.holdout_first, spec.holdout_last) == (
        nineteen.holdout_first,
        nineteen.holdout_last,
    )
    assert spec.min_dsr is None and spec.min_positive_years == 2 and spec.max_abs_beta == 0.3
