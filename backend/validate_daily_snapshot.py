"""Validate the exact publication session from archived source files."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from backend.snapshot_store import find_raw

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DERIVED = {"etf": ("etf", "ticker"), "country_adr": ("country_adr", "country")}


def validate_derived(panel: pd.DataFrame, members: pd.DataFrame, asof: str, group: str) -> None:
    needed = {"date", group, "icc", "method", "status"}
    if not needed.issubset(panel) or panel.empty or panel[group].isna().any() or panel[group].duplicated().any():
        raise ValueError(f"Invalid {group} derived panel")
    for frame in (panel, members):
        if frame.empty or "date" not in frame or frame["date"].isna().any() or set(frame["date"].astype(str)) != {asof}:
            raise ValueError(f"Invalid {group} derived date/constituents: expected {asof}")
    good = np.isfinite(pd.to_numeric(panel["icc"], errors="coerce")) & ~panel["method"].astype(str).str.contains("unavailable", case=False)
    if good.sum() == 0:
        raise ValueError(f"No usable {group} ICC estimates")


def find_derived(data: Path, kind: str, asof: str):
    prefix, group = DERIVED[kind]
    folder = data / "derived" / kind / asof[:7].replace("-", "")
    # Both filename schemes exist historically. Prefer the original website's YYYY_MM_DD.
    for tag in (asof.replace("-", "_"), asof[:4] + "_" + asof[5:].replace("-", "")):
        panel_path = folder / f"{prefix}_icc_{tag}.csv"
        member_path = folder / f"{prefix}_constituents_{tag}.csv"
        if not panel_path.is_file() or not member_path.is_file():
            continue
        try:
            panel, members = pd.read_csv(panel_path), pd.read_csv(member_path)
            validate_derived(panel, members, asof, group)
            return panel_path, member_path
        except (ValueError, OSError) as exc:
            print(f"[derived] invalid {panel_path}: {exc}")
    return None


def core_ready(data: Path, asof: str) -> bool:
    return all(find_raw(data, universe, asof) is not None for universe in ("usall", "sp500"))


def publication_ready(data: Path, asof: str) -> bool:
    if not core_ready(data, asof):
        return False
    # Offline rebuilds may publish the latest core/index history while retaining
    # the last valid ETF/Country panels. Live collection still requires fresh derived data.
    if os.environ.get("ICC_ALLOW_STALE_DERIVED", "false").lower() == "true":
        return True
    return all(find_derived(data, k, asof) is not None for k in DERIVED)


def main():
    asof = os.environ["ICC_ASOF_DATE"]
    allow_stale_derived = os.environ.get("ICC_ALLOW_STALE_DERIVED", "false").lower() == "true"
    if not publication_ready(DATA, asof):
        raise RuntimeError(f"Missing or invalid raw/derived inputs for {asof}; refusing to publish")
    if allow_stale_derived:
        print(f"[validate] core source panels valid for {asof}; optional ETF/Country panels may remain at last available date")
    else:
        print(f"[validate] all required source panels valid for {asof}")


if __name__ == "__main__":
    main()
