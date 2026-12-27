"""Find missing core sessions hidden behind a more recent successful close."""
from __future__ import annotations

from datetime import date, timedelta
import json

from backend import recover_sp500_from_usall, repair_yfinance_history as history
from backend.snapshot_store import find_raw


CORE = ("usall", "sp500")
WINDOW = 10


def inspect_recent(target: date) -> tuple[bool, dict[date, list[str]]]:
    """Read the published and archived core pairs before making any requests."""
    repo, data = history.REPO, history.DATA_DIR
    manifest = json.loads((repo / "docs/data/source_manifest.json").read_text())
    cutoff = json.loads((repo / "config/legacy_snapshot_manifest.json").read_text())["cutoff_date"]
    if manifest["asof_date"] != target.isoformat():
        raise ValueError("Latest publication must be complete before repairing earlier gaps")
    published = {(row["universe"], row["date"]) for row in manifest["raw"]}
    sessions = history.trading_sessions(target - timedelta(days=31), target - timedelta(days=1))
    rebuild = False
    gaps = {}
    for session in reversed(sessions[-WINDOW:]):
        day = session.isoformat()
        if day <= cutoff:
            break
        missing = []
        for universe in CORE:
            archived = find_raw(data, universe, day)
            if (universe, day) in published:
                if archived is None:
                    raise RuntimeError(f"Previously published {universe} missing from archive for {day}")
            elif archived is not None:
                # Recovery committed its checkpoint before an interrupted deployment.
                rebuild = True
            else:
                missing.append(universe)
        if missing:
            gaps[session] = missing
    return rebuild, gaps


def reconcile(target: date) -> bool:
    """Run only after the latest close is safely published. Return whether to rebuild."""
    rebuild, gaps = inspect_recent(target)
    for session, missing in gaps.items():
        day = session.isoformat()
        if "sp500" in missing and recover_sp500_from_usall.recover(day) == "saved":
            rebuild = True
            missing.remove("sp500")
        if not missing:
            continue
        # End the seed search at the hole itself. A later original cannot
        # contribute membership or forecasts to an earlier observation.
        result = history.run(end_date=session, universes=missing, max_seed_age_sessions=WINDOW,
                             min_coverage=0.80, batch_size=100, target_only=True)
        if result["saved"]:
            rebuild = True
        for entry in result["skipped"]:
            print(f"::warning::{entry['universe']} gap on {day} remains open: {entry['reason']}")
        if any(entry.get("recovered_rows") == 0 for entry in result["skipped"]):
            print("::warning::No usable historical prices. Deferring older gaps to the next scheduled check.")
            break
    return rebuild
