"""Choose collection, offline rebuild, or no-op without inventing historical data."""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from backend.market_calendar import EASTERN, latest_completed_session_date
from backend.snapshot_store import raw_meta
from backend.validate_daily_snapshot import core_ready, publication_ready


def decide(data: Path, now: datetime, *, manual: bool, rebuild_only: bool) -> tuple[str, str, str]:
    target = latest_completed_session_date(now).isoformat()
    today = now.astimezone(EASTERN).date().isoformat()
    if today == target and not rebuild_only:
        return "collect", target, "completed current session"
    if manual or rebuild_only:
        candidates = {
            meta["date"] for p in data.glob("*/*.csv")
            if (meta := raw_meta(p)) and meta["universe"] == "usall" and meta["date"] <= target
        }
        for day in sorted(candidates, reverse=True):
            # A rebuild must not roll back current core/index history just because
            # optional ETF/Country derived panels have not refreshed for that day.
            # Collection/manual publication still requires all derived panels.
            ready = core_ready(data, day) if rebuild_only else publication_ready(data, day)
            if ready:
                reason = (
                    "offline rebuild of latest complete core archived session; "
                    "optional derived panels may remain at their last available date"
                    if rebuild_only
                    else "offline rebuild of latest fully published session"
                )
                return "rebuild", day, reason
    return "skip", target, "no current completed session or eligible archived inputs; no live backfill"


def main():
    mode, target, reason = decide(
        Path("data"), datetime.now(EASTERN),
        manual=os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch",
        rebuild_only=os.environ.get("REBUILD_ONLY", "false").lower() == "true",
    )
    values = {"mode": mode, "target_date": target, "reason": reason}
    for key, value in values.items():
        print(f"{key}={value}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
        for key, value in values.items():
            fh.write(f"{key}={value}\n")


if __name__ == "__main__":
    main()
