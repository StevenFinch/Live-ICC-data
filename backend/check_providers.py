"""Read-only integration check of ICC sources. Never build or save a snapshot."""
from __future__ import annotations

from datetime import date, datetime
import json
import os
from pathlib import Path

from backend import icc_market_live as live
from backend.holdings_sources import fetch_best_holdings
from backend.market_calendar import EASTERN, is_market_open, latest_completed_session_date
from backend.reconcile_recent import inspect_recent
from backend.repair_yfinance_history import download_close_prices
from backend.run_extra_indices import ALTERNATE_URLS, FETCHERS, constituents_from_url


SAMPLE = ["AAPL", "AMZN", "GOOG", "JPM", "META", "MSFT", "NVDA", "WMT"]


def main():
    now = datetime.now(EASTERN)
    close = latest_completed_session_date(now)
    # During trading hours quotes may already belong to the open session.
    intraday = is_market_open(now)
    day = now.date() if intraday else close
    os.environ["ICC_ASOF_DATE"] = day.isoformat()
    print(f"[probe] quote date {day}, completed close {close}")
    failures = []

    def check(name, load):
        try:
            print(f"[probe] {name}: {load()}", flush=True)
        except Exception as exc:
            failures.append(name)
            print(f"[probe] {name} failed: {type(exc).__name__}: {exc}", flush=True)

    def universe(name):
        symbols = set(live.get_us_tickers() if name == "usall" else live._index_tickers(name))
        if name in {"usall", "sp500"} and (len(symbols) < (3000 if name == "usall" else 490)
                                          or not set(SAMPLE) <= symbols):
            raise ValueError(f"unexpected membership, {len(symbols)} symbols, missing {sorted(set(SAMPLE)-symbols)}")
        return f"{len(symbols)} tickers"

    def quotes():
        rows, diag = live.get_live_panel_with_diagnostics(SAMPLE, retry_transient=True)
        errors = diag.loc[~diag.ticker.isin(rows.get("ticker", [])), ["ticker", "unavailable_reason"]]
        print(f"[probe] quote failures {errors.to_dict('records')}")
        if len(rows) != len(SAMPLE) or not diag.quote_date.eq(day.isoformat()).all():
            raise ValueError(f"usable {len(rows)}/{len(SAMPLE)}")
        return f"{len(rows)}/{len(SAMPLE)} dated quotes with ICC"

    def history():
        prices = download_close_prices(SAMPLE, close, close, needed={s: {close.isoformat()} for s in SAMPLE})
        missing = [s for s in SAMPLE if close.isoformat() not in prices.get(s, {})]
        if missing:
            raise ValueError(f"missing close for {missing}")
        return f"{len(prices)}/{len(SAMPLE)} dated closes"

    def recent():
        manifest = json.loads(Path("docs/data/source_manifest.json").read_text())
        published = date.fromisoformat(manifest["asof_date"])
        behind, gaps = inspect_recent(published)
        if behind or gaps:
            raise ValueError(f"unpublished core files={behind}, missing sessions={gaps}")
        return f"publication {published}, no missing recent core sessions"

    def holdings(ticker):
        panel = fetch_best_holdings(ticker)
        total = panel.weight.sum()
        if len(panel) < 5 or not 0 < total <= 1.02:
            raise ValueError(f"unexpected holdings, {len(panel)} rows and {total:.2%} weight")
        return f"{panel.source.iloc[0]}, {len(panel)} holdings, {total:.2%} reported weight"

    def alternate(name, lower, upper):
        symbols = set(constituents_from_url(ALTERNATE_URLS[name], lower, upper))
        current = set(live._index_tickers(name))
        diff = sorted(symbols ^ current)
        if diff:
            raise ValueError(f"membership differs for {diff}")
        return f"{len(symbols)} matching symbols"

    check("archive", recent)
    for name in ("usall", "sp500", *FETCHERS):
        check(name, lambda: universe(name))
    for name, lower, upper in (("dow30", 30, 30), ("ndx100", 90, 115), ("sp500", 490, 520)):
        check(f"{name} alternate", lambda: alternate(name, lower, upper))
    check("live", quotes)
    check("history", history)
    for etf in ("SPY", "VTI"):
        check(etf, lambda: holdings(etf))
    if failures:
        raise RuntimeError(f"ICC provider check failed for {', '.join(failures)}")


if __name__ == "__main__":
    main()
