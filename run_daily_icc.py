"""Collect complete current-session ICC snapshots with a guarded source outage fallback.

The required US-all and S&P 500 panels stay immutable.  When Yahoo's quote
summary starts returning 401s after US-all was saved, derive *only* the S&P 500
membership subset from the same-session US-all raw snapshot.  Never substitute
prior-session prices or lower the 250-firm quality floor.
"""
from __future__ import annotations

import os
from pathlib import Path

from backend.market_calendar import require_live_session
from backend.snapshot_store import MIN_ROWS, find_raw, save_raw, validate_raw
from backend.icc_market_live import (
    get_us_tickers, _index_tickers, get_live_panel_with_diagnostics, _write_coverage,
)

DATA = Path(__file__).resolve().parent / "data"


def same_session_index_subset(data: Path, asof: str, symbols: list[str]):
    """Reuse current-session company observations, not yesterday's values.

    A subset must clear both the existing 250-row floor and 80% coverage of
    last available original index constituent universe before publication.
    """
    source = find_raw(data, "usall", asof)
    if source is None:
        return None
    _, current = source
    requested = {s.upper().replace(".", "-") for s in symbols}
    eligible = current.loc[current["ticker"].astype(str).isin(requested)].copy()
    required = max(MIN_ROWS["sp500"], -(-4 * len(requested) // 5))
    if len(eligible) < required:
        print(f"[daily] same-session S&P 500 subset incomplete: {len(eligible)}/{len(requested)}, needs {required}")
        return None
    return validate_raw(eligible, asof, min_rows=required)


def main():
    asof = require_live_session().isoformat()
    os.environ["ICC_ASOF_DATE"] = asof
    for universe, getter in (("usall", get_us_tickers), ("sp500", lambda: _index_tickers("sp500"))):
        existing = find_raw(DATA, universe, asof)
        if existing:
            print(f"[daily] preserve {existing[0]}")
            continue
        symbols = sorted(set(getter()))
        if universe == "sp500":
            # S&P 500 is a subset of US-all.  The earlier collector already
            # fetched these same-day records; avoid 503 redundant Yahoo calls.
            subset = same_session_index_subset(DATA, asof, symbols)
            if subset is not None:
                path = save_raw(DATA, universe, asof, subset)
                print(f"[daily] saved same-session S&P 500 subset {path} ({len(subset)}/{len(symbols)})")
                continue
        panel, diag = get_live_panel_with_diagnostics(symbols)
        _write_coverage(universe, symbols, panel, diag)  # Persist diagnostics even on low coverage.
        path = save_raw(DATA, universe, asof, panel)
        print(f"[daily] saved {path}")


if __name__ == "__main__":
    main()
