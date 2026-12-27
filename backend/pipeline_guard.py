"""Choose collection, offline rebuild, or no-op without inventing historical data."""
from __future__ import annotations

import json
import os
from datetime import date, datetime
from pathlib import Path

from backend.market_calendar import EASTERN, latest_completed_session_date
from backend.snapshot_store import raw_meta
from backend.validate_daily_snapshot import core_ready, publication_ready


def decide(data: Path, now: datetime, *, manual: bool, rebuild_only: bool, recover_missing: bool = False) -> tuple[str, str, str]:
    target = latest_completed_session_date(now).isoformat()
    today = now.astimezone(EASTERN).date().isoformat()
    if today == target and not rebuild_only:
        return "collect", target, "completed current session"
    # Never backcast the current session while its normal live collection can
    # still run. A delayed or next-morning recovery uses historical closes only.
    if recover_missing and today != target and not core_ready(data, target):
        return "repair", target, "latest completed prior session is missing valid core snapshots; historical-close backcast"
    if recover_missing and today != target and not manual and not rebuild_only:
        # An interrupted run may already have committed all raw files. Only
        # treat it as published once the post-deployment manifest caught up.
        docs = data.parent / "docs"
        if docs.is_dir():
            try:
                published = json.loads((docs / "data/source_manifest.json").read_text())["asof_date"]
            except (OSError, ValueError, KeyError, TypeError):
                published = None
            if published != target:
                return "rebuild", target, "core archived but site publication is incomplete"
    if manual or rebuild_only:
        candidates = {
            meta["date"] for p in data.glob("*/*.csv")
            if (meta := raw_meta(p)) and meta["universe"] == "usall" and meta["date"] <= target
        }
        for day in sorted(candidates, reverse=True):
            # Every offline rebuild permits stale optional panels; do not roll
            # back validated core history merely because optional sources lag.
            if core_ready(data, day):
                return "rebuild", day, (
                    "offline rebuild of latest complete core archived session; "
                    "optional derived panels may remain at their last available date"
                )
    return "skip", target, "no current completed session or eligible archived inputs; no live backfill"


def main():
    event = os.environ.get("GITHUB_EVENT_NAME")
    rebuild_only = os.environ.get("REBUILD_ONLY", "false").lower() == "true"
    mode, target, reason = decide(
        Path("data"), datetime.now(EASTERN),
        manual=event == "workflow_dispatch",
        rebuild_only=rebuild_only,
        # Pushes remain offline unless a prior completed session is missing;
        # an explicit manual rebuild_only request always stays offline.
        recover_missing=event in {"schedule", "push"} or (event == "workflow_dispatch" and not rebuild_only),
    )
    if mode == "skip" and event == "schedule" and not rebuild_only:
        from backend.reconcile_recent import reconcile
        if reconcile(date.fromisoformat(target)):
            mode = "rebuild"
            reason = "recent core history recovered, retaining latest publication date"
    values = {"mode": mode, "target_date": target, "reason": reason}
    for key, value in values.items():
        print(f"{key}={value}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
        for key, value in values.items():
            fh.write(f"{key}={value}\n")


if __name__ == "__main__":
    main()
