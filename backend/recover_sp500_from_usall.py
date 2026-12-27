"""Restore a missing S&P 500 snapshot from a valid same-session US-all snapshot.

This is NOT a historical backcast: each selected row was independently fetched
and archived for the exact target NYSE session.  No historical price or frozen
fundamental is substituted.
"""
from __future__ import annotations

import argparse
from datetime import date

from backend.market_calendar import latest_completed_session_date
from backend.snapshot_store import find_raw, save_raw
from run_daily_icc import DATA, membership, same_session_index_subset


def recover(asof: str) -> str:
    requested = date.fromisoformat(asof)
    if requested > latest_completed_session_date():
        raise ValueError("Cannot recover a session before its official close")
    existing = find_raw(DATA, "sp500", asof)
    if existing:
        print(f"[recovery] preserve existing S&P 500 {existing[0]}")
        return "preserved"
    if find_raw(DATA, "usall", asof) is None:
        print(f"[recovery] no same-session US-all for {asof}; defer to separately labelled historical backcast")
        return "unavailable"
    try:
        symbols = membership(DATA, asof, live=False)
    except (OSError, ValueError) as exc:
        print(f"[recovery] invalid archived membership: {exc}")
        return "unavailable"
    if not symbols:
        print(f"[recovery] no archived membership for {asof}. Use labelled backcast.")
        return "unavailable"
    panel = same_session_index_subset(DATA, asof, symbols)
    if panel is None:
        print(f"[recovery] insufficient same-session S&P 500 coverage for {asof}; refusing publication")
        return "incomplete"
    out = save_raw(DATA, "sp500", asof, panel)
    print(f"[recovery] saved {out}, {len(panel)} rows from exact-date US-all")
    return "saved"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True)
    args = parser.parse_args()
    recover(args.date)


if __name__ == "__main__":
    main()
