"""Collect today's ETF and country panels once, from the exact raw session."""
from __future__ import annotations

import os
from pathlib import Path

from backend.market_calendar import require_live_session
from backend.snapshot_store import atomic_csv, find_raw
from backend.validate_daily_snapshot import DERIVED, find_derived, validate_derived
from backend.holdings_sources import build_etf_icc_panel
from backend.country_adr_sources import build_country_region_icc_panel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def main() -> None:
    asof = os.environ["ICC_ASOF_DATE"]
    raw = find_raw(DATA, "usall", asof)
    if raw is None:
        raise RuntimeError(f"No valid US-all snapshot for {asof}")
    pending = [kind for kind in DERIVED if find_derived(DATA, kind, asof) is None]
    if not pending:
        print(f"[derived] all {asof} panels already archived")
        return
    require_live_session()
    if "data_status" in raw[1] and raw[1]["data_status"].fillna("").ne("").any():
        raise RuntimeError("Refusing to mix a historical backcast with live holdings")
    errors = []
    for kind in pending:
        try:
            _archive(kind, raw[1], asof)
        except Exception as exc:
            errors.append(f"{kind}: {type(exc).__name__}: {exc}")
    if errors:
        raise RuntimeError("Derived panel refresh failed: " + " | ".join(errors))


def _archive(kind, base, asof):
    prefix, group = DERIVED[kind]
    if kind == "etf":
        panel, members = build_etf_icc_panel(base, asof, config_path=ROOT / "config" / "etfs.csv", repo_root=ROOT)
    else:
        panel, members = build_country_region_icc_panel(asof, repo_root=ROOT, base_usall=base)
    validate_derived(panel, members, asof, group)
    folder = DATA / "derived" / kind / asof[:7].replace("-", "")
    tag = asof.replace("-", "_")
    panel_path = folder / f"{prefix}_icc_{tag}.csv"
    member_path = folder / f"{prefix}_constituents_{tag}.csv"
    atomic_csv(member_path, members)
    atomic_csv(panel_path, panel)
    print(f"[derived] archived {panel_path}: {len(panel)} rows")


if __name__ == "__main__":
    main()
