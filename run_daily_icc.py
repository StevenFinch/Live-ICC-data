"""Collect a session once, exclusively after that session's NYSE close."""
from __future__ import annotations

import os
from pathlib import Path

from backend.market_calendar import require_live_session
from backend.snapshot_store import find_raw, save_raw
from backend.icc_market_live import get_us_tickers, _index_tickers, get_live_panel_with_diagnostics, _write_coverage

DATA = Path(__file__).resolve().parent / "data"


def main():
    asof = require_live_session().isoformat()
    os.environ["ICC_ASOF_DATE"] = asof
    for universe, getter in (("usall", get_us_tickers), ("sp500", lambda: _index_tickers("sp500"))):
        existing = find_raw(DATA, universe, asof)
        if existing:
            print(f"[daily] preserve {existing[0]}")
            continue
        symbols = sorted(set(getter()))
        panel, diag = get_live_panel_with_diagnostics(symbols)
        path = save_raw(DATA, universe, asof, panel)
        _write_coverage(universe, symbols, panel, diag)
        print(f"[daily] saved {path}")


if __name__ == "__main__":
    main()
