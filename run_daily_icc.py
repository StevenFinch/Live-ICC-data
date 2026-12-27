"""Collect validated same-session core ICC snapshots. Never mix live and backcast rows."""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import pandas as pd

from backend.market_calendar import require_live_session
from backend.snapshot_store import MIN_ROWS, atomic_csv, find_raw, save_raw, validate_raw
from backend.icc_market_live import (
    get_us_tickers, _index_tickers, get_live_panel_with_diagnostics, _write_coverage,
)

DATA = Path(__file__).resolve().parent / "data"


def membership(data: Path, asof: str, *, live: bool) -> list[str]:
    """Pin the constituents used for this close. A prior session may only read its own list."""
    path = data / "membership" / asof[:7].replace("-", "") / f"sp500_{asof}.csv"
    if path.exists():
        frame = pd.read_csv(path, keep_default_na=False, dtype=str)
        if not {"date", "ticker"} <= set(frame) or set(frame.date) != {asof}:
            raise ValueError(f"Invalid membership for {asof}")
        symbols = frame.ticker.tolist()
    elif live:
        symbols = _index_tickers("sp500")
    else:
        return []
    symbols = sorted({s.strip().upper().replace(".", "-") for s in symbols if s.strip()})
    if not 490 <= len(symbols) <= 520:
        raise ValueError(f"Invalid S&P 500 constituent count: {len(symbols)}")
    if not path.exists():
        atomic_csv(path, pd.DataFrame({"date": asof, "ticker": symbols}))
    return symbols


def original_rows(frame: pd.DataFrame) -> bool:
    return "data_status" not in frame or not frame["data_status"].fillna("").ne("").any()


def _sp500_floor(count: int) -> int:
    return max(MIN_ROWS["sp500"], (4 * count + 4) // 5)


def same_session_index_subset(data: Path, asof: str, symbols: list[str], *, supplement=False, deadline=None):
    """Keep same-day matches. Only a live run may request additional observations."""
    source = find_raw(data, "usall", asof)
    if source is None or not original_rows(source[1]):
        return None
    requested = {s.upper().replace(".", "-") for s in symbols}
    eligible = source[1].loc[source[1]["ticker"].isin(requested)].copy()
    required = _sp500_floor(len(requested))
    missing = sorted(requested - set(eligible["ticker"]))
    if supplement and missing:
        extra, diag = get_live_panel_with_diagnostics(missing, deadline=deadline)
        _write_coverage("sp500_missing", missing, extra, diag)
        if not extra.empty:
            if not original_rows(extra) or not set(extra["ticker"]).issubset(missing):
                raise ValueError("Unexpected S&P 500 supplement")
            eligible = pd.concat([eligible, extra], ignore_index=True)
    if len(eligible) < required:
        print(f"[daily] same-session S&P 500 subset incomplete: {len(eligible)}/{len(requested)}, needs {required}")
        return None
    return validate_raw(eligible, asof, min_rows=required)


def main():
    asof = require_live_session().isoformat()
    os.environ["ICC_ASOF_DATE"] = asof
    deadline = time.monotonic() + 85 * 60  # leave room for validation and recovery
    usall = find_raw(DATA, "usall", asof)
    sp500 = find_raw(DATA, "sp500", asof)
    if usall and sp500:
        print(f"[daily] preserve complete core for {asof}")
        return
    try:
        members = membership(DATA, asof, live=True) if not sp500 else []
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"::warning::No verified S&P 500 membership for {asof}: {exc}")
        members = []

    if not usall:
        universe = set(get_us_tickers())
        # Collect index members early. Shuffle the remainder reproducibly to
        # avoid systematic alphabetic gaps if Yahoo stops responding mid-run.
        priority = sorted(universe.intersection(members))
        rest = sorted(universe.difference(members))
        random.Random(asof).shuffle(rest)
        symbols = priority + rest
        panel, diag = get_live_panel_with_diagnostics(symbols, retry_transient=True, deadline=deadline)
        _write_coverage("usall", symbols, panel, diag)
        if not panel.empty and members:
            # A later market-wide interruption need not discard a complete index.
            index = panel.loc[panel["ticker"].isin(members)]
            if len(index) >= _sp500_floor(len(members)) and (
                len(diag) != len(symbols) or len(panel) < MIN_ROWS["usall"]
            ):
                save_raw(DATA, "sp500", asof, index, minimum=_sp500_floor(len(members)))
        if panel.empty or len(diag) != len(symbols):
            raise RuntimeError(f"Incomplete US-all sweep: attempted {len(diag)}/{len(symbols)}, usable {len(panel)}")
        path = save_raw(DATA, "usall", asof, panel.sort_values("ticker"))
        print(f"[daily] saved {path} ({len(panel)} companies)")

    if not sp500:
        subset = same_session_index_subset(DATA, asof, members, supplement=True, deadline=deadline) if members else None
        if subset is None:
            raise RuntimeError("Insufficient original S&P 500 observations. Need labelled recovery.")
        path = save_raw(DATA, "sp500", asof, subset, minimum=_sp500_floor(len(members)))
        print(f"[daily] saved {path} ({len(subset)}/{len(members)})")


if __name__ == "__main__":
    main()
