"""Validate generated site data and download catalog before publishing."""
from __future__ import annotations

import csv
import json
import math
import os
import re
from pathlib import Path
from urllib.parse import urlparse

FAMILIES = ("marketwide", "value", "industry", "indices", "etf", "country")
INDEX_FAMILIES = {"dow30", "ndx100", "rut1000", "sp100", "sp400", "sp500", "sp600"}
MAX_SITE_BYTES = 850 * 1024**2
MAX_FILE_BYTES = 90 * 1024**2



RAW_INDEX_PATTERN = re.compile(
    r"^icc_live_(dow30|ndx100|rut1000|sp100|sp400|sp500|sp600)_(\d{4})_(\d{4})(?:_r\d+)?\.csv$"
)


def is_reconstructed_backcast_file(path: Path) -> bool:
    """Return true only when every row in a raw CSV is explicitly a backcast."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "data_status" not in reader.fieldnames:
            return False
        statuses = {
            str(row.get("data_status") or "").strip()
            for row in reader
        }
    if "reconstructed_backcast" in statuses and statuses != {"reconstructed_backcast"}:
        raise ValueError(f"Mixed data_status values in reconstructed backcast file: {path}")
    return statuses == {"reconstructed_backcast"}


def expected_index_snapshot_pairs(repo_root: Path, target: str) -> set[tuple[str, str]]:
    """Build the publication contract from frozen originals plus audited/new snapshots."""
    legacy_path = repo_root / "config" / "legacy_snapshot_manifest.json"
    if not legacy_path.is_file():
        raise ValueError(f"Missing legacy snapshot manifest: {legacy_path}")
    legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
    cutoff = str(legacy.get("cutoff_date") or "")
    frozen = {
        str(item["path"]): item
        for item in legacy.get("snapshots", [])
    }

    expected: set[tuple[str, str]] = set()
    for item in frozen.values():
        universe = str(item.get("universe") or "").lower()
        snapshot_date = str(item.get("date") or "")
        if universe in INDEX_FAMILIES and snapshot_date and snapshot_date <= target:
            # Use the frozen actual date, not a legacy filename that may disagree.
            expected.add((universe, snapshot_date))

    raw_data_dir = repo_root / "data"
    for raw_path in raw_data_dir.glob("*/icc_live_*.csv"):
        match = RAW_INDEX_PATTERN.match(raw_path.name)
        if not match:
            continue
        universe, year, month_day = match.groups()
        raw_date = f"{year}-{month_day[:2]}-{month_day[2:]}"
        if raw_date > target:
            continue
        relative = raw_path.relative_to(repo_root).as_posix()
        if relative in frozen:
            continue
        if cutoff and raw_date <= cutoff and not is_reconstructed_backcast_file(raw_path):
            # Preserve the legacy cutoff for unverified pre-cutoff revisions.
            continue
        expected.add((universe, raw_date))
    return expected


def validate_index_history(data: Path, catalog: dict, manifest: dict, target: str, repo_root: Path) -> None:
    """Always verify historical index completeness, even when today's optional index fetch is stale."""
    index_downloads = catalog.get("families", {}).get("indices", {})
    history_rel = index_downloads.get("daily_history_csv")
    if not history_rel:
        raise ValueError("Missing indices daily-history download in catalog")
    history_path = data.parent / str(history_rel).removeprefix("./")
    if not history_path.exists():
        raise ValueError(f"Missing indices daily-history file: {history_path}")
    with history_path.open("r", encoding="utf-8", newline="") as handle:
        history_rows = list(csv.DictReader(handle))

    expected_pairs = expected_index_snapshot_pairs(repo_root, target)
    manifest_pairs = {
        (str(row.get("universe") or "").lower(), str(row.get("date") or ""))
        for row in manifest["raw"]
        if str(row.get("universe") or "").lower() in INDEX_FAMILIES
    }
    if manifest_pairs != expected_pairs:
        missing_manifest = sorted(expected_pairs - manifest_pairs)
        unexpected_manifest = sorted(manifest_pairs - expected_pairs)
        raise ValueError(
            "Source manifest index snapshots mismatch: "
            f"missing={len(missing_manifest)}, unexpected={len(unexpected_manifest)}; "
            f"first missing={missing_manifest[:12]}, first unexpected={unexpected_manifest[:12]}"
        )

    published_pairs = {
        (
            (row.get("family") or row.get("universe") or row.get("index") or "").lower(),
            row.get("date") or row.get("asof_date") or "",
        )
        for row in history_rows
        if (row.get("family") or row.get("universe") or row.get("index") or "").lower() in INDEX_FAMILIES
    }
    if published_pairs != expected_pairs:
        missing_pairs = sorted(expected_pairs - published_pairs)
        unexpected_pairs = sorted(published_pairs - expected_pairs)
        raise ValueError(
            "Published index daily history mismatch: "
            f"missing={len(missing_pairs)}, unexpected={len(unexpected_pairs)}; "
            f"first missing={missing_pairs[:12]}, first unexpected={unexpected_pairs[:12]}"
        )


def validate_site(docs: Path, target: str, source_commit: str) -> None:
    data = docs / "data"
    for family in FAMILIES:
        path = data / f"{family}.json"
        payload = json.loads(path.read_text())
        latest = payload["latest"]
        if not latest:
            raise ValueError(f"Empty latest family {family}")
        if any(r["date"] > target for r in latest):
            raise ValueError(f"Future rows in {family}")
        latest_dates = {r["date"] for r in latest}
        allow_stale_derived = (
            family in {"etf", "country"}
            and os.environ.get("ICC_ALLOW_STALE_DERIVED", "false").lower() == "true"
        )
        if allow_stale_derived:
            # Historical yfinance repair does not fabricate point-in-time ETF
            # holdings or ADR universes. Keep their actual last observation date.
            if any(value > target for value in latest_dates):
                raise ValueError(f"Future derived observations in {family}: {latest_dates}")
        elif family != "indices" and latest_dates != {target}:
            raise ValueError(f"Wrong latest session in {family}: {latest_dates}")
        if family == "indices":
            require_all_indexes = os.environ.get("ICC_REQUIRE_ALL_INDEXES_CURRENT", "false").lower() == "true"
            index_dates = {r.get("family"): r["date"] for r in latest}
            stale = {name: index_dates.get(name) for name in sorted(INDEX_FAMILIES) if index_dates.get(name) != target}
            if stale and require_all_indexes:
                raise ValueError(f"Index families missing publication session {target}: {stale}")
            if index_dates.get("sp500") != target:
                raise ValueError("S&P 500 index is missing for publication session")
        if family == "marketwide" and {r["family"] for r in latest} != {"all_market", "sp500"}:
            raise ValueError("Marketwide series missing")
        value_key = "ivp" if family == "value" else "icc" if family in {"etf", "country"} else "daily_icc"
        if not any(isinstance(r.get(value_key), (int, float)) and math.isfinite(r[value_key]) for r in latest):
            raise ValueError(f"No finite indicator in {family}")

    catalog = json.loads((data / "downloads_catalog.json").read_text())
    manifest = json.loads((data / "source_manifest.json").read_text())
    if manifest["source_commit"] != source_commit or manifest["asof_date"] != target:
        raise ValueError("Incorrect source provenance")
    raw_records = {r["csv"]: r for r in manifest["raw"]}
    if not raw_records or not manifest["derived"]:
        raise ValueError("Missing source manifest")

    # Backward-compatible files are still consumed by older charts and scripts.
    for legacy_name, family_name in (("market_icc.json", "marketwide"), ("index_icc.json", "indices")):
        legacy = json.loads((data / legacy_name).read_text())
        canonical = json.loads((data / f"{family_name}.json").read_text())
        if legacy.get("latest") != canonical.get("latest"):
            raise ValueError(f"Stale legacy latest payload: {legacy_name}")
        daily = legacy.get("daily") or []
        if not daily or max(row.get("date", "") for row in daily) != target:
            raise ValueError(f"Stale legacy daily history: {legacy_name}")
        if legacy.get("downloads", {}).get("daily") != canonical.get("downloads", {}).get("daily_history_csv"):
            raise ValueError(f"Legacy download path mismatch: {legacy_name}")

    snapshot_index = json.loads((data / "all_snapshot_files.json").read_text())
    manifest_sources = {row["source_file"] for row in manifest["raw"]}
    index_sources = {row["source_file"] for row in snapshot_index.get("rows", [])}
    if snapshot_index.get("asof_date") != target or index_sources != manifest_sources:
        raise ValueError("Legacy all_snapshot_files index is stale or incomplete")

    # Historical completeness is always strict. Only same-day freshness of
    # optional index families is controlled by ICC_REQUIRE_ALL_INDEXES_CURRENT.
    validate_index_history(data, catalog, manifest, target, Path(__file__).resolve().parents[1])

    def check(item):
        if isinstance(item, dict):
            for key, val in item.items():
                if key in {"csv", "latest_csv", "daily_history_csv", "monthly_history_csv", "all_zip", "download_all_zip"} and val:
                    if val.startswith("./"):
                        p = docs / val[2:]
                        if not p.is_file() or p.stat().st_size == 0:
                            raise ValueError(f"Broken download reference: {val}")
                    elif key == "csv" and val in raw_records:
                        parsed = urlparse(val)
                        if parsed.scheme != "https" or parsed.netloc != "raw.githubusercontent.com" or f"/{source_commit}/" not in parsed.path:
                            raise ValueError(f"Unpinned raw file: {val}")
                    else:
                        raise ValueError(f"Unexpected link: {val}")
                else:
                    check(val)
        elif isinstance(item, list):
            for val in item:
                check(val)
    check(catalog)

    files = [p for p in docs.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    large = [str(p) for p in files if p.stat().st_size > MAX_FILE_BYTES]
    if large or size > MAX_SITE_BYTES:
        raise RuntimeError(f"Pages storage guard: {size / 1024**2:.1f} MiB; oversized files={large}")
    print(f"[site] verified {len(files)} files, {size / 1024**2:.1f} MiB, all catalog paths and source commit")


if __name__ == "__main__":
    validate_site(Path("docs"), os.environ["ICC_ASOF_DATE"], os.environ["ICC_SOURCE_COMMIT"])
