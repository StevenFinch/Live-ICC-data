"""NYSE trading-session helpers shared by the daily ICC pipeline.

All timestamps are interpreted in America/New_York. The as-of date is the
latest completed NYSE session, not simply the runner's calendar date.
"""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas_market_calendars as mcal

EASTERN = ZoneInfo("America/New_York")
UTC = timezone.utc


def _as_eastern(now: datetime | None = None) -> datetime:
    value = now or datetime.now(EASTERN)
    if value.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    return value.astimezone(EASTERN)


def _session_schedule(start: date, end: date):
    return mcal.get_calendar("NYSE").schedule(
        start_date=start.isoformat(),
        end_date=end.isoformat(),
    )


def is_market_open(now: datetime | None = None) -> bool:
    """Return True only while the NYSE regular session is in progress."""
    eastern = _as_eastern(now)
    schedule = _session_schedule(eastern.date(), eastern.date())
    if schedule.empty:
        return False

    session = schedule.iloc[0]
    current_utc = eastern.astimezone(UTC)
    market_open = session["market_open"].to_pydatetime()
    market_close = session["market_close"].to_pydatetime()
    return market_open <= current_utc < market_close


def latest_completed_session_date(now: datetime | None = None) -> date:
    """Return the latest NYSE session whose official close has passed."""
    eastern = _as_eastern(now)
    schedule = _session_schedule(
        eastern.date() - timedelta(days=31),
        eastern.date(),
    )
    if schedule.empty:
        raise RuntimeError("NYSE calendar returned no sessions in the lookback window")

    current_utc = eastern.astimezone(UTC)
    completed = schedule.loc[schedule["market_close"] <= current_utc]
    if completed.empty:
        raise RuntimeError(
            f"No completed NYSE session found on or before {eastern.isoformat()}"
        )

    return completed.index[-1].date()


def get_asof_date(now: datetime | None = None) -> date:
    """Honor an explicit pipeline date, otherwise use the latest completed session."""
    override = os.environ.get("ICC_ASOF_DATE", "").strip()
    if not override:
        return latest_completed_session_date(now)

    try:
        requested = date.fromisoformat(override)
    except ValueError as exc:
        raise ValueError(f"Invalid ICC_ASOF_DATE: {override!r}") from exc

    schedule = _session_schedule(requested, requested)
    if schedule.empty:
        raise ValueError(f"ICC_ASOF_DATE is not an NYSE trading session: {override}")
    return requested


def require_live_session(now: datetime | None = None) -> date:
    """Reject any attempt to label today's live quotes with a different session."""
    eastern = _as_eastern(now)
    target = get_asof_date(eastern)
    if target != eastern.date() or target != latest_completed_session_date(eastern):
        raise RuntimeError(f"Live collection is only allowed after today's session closes: {target}")
    return target
