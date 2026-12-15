"""Validate generated site data and download catalog before publishing."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from urllib.parse import urlparse

FAMILIES = ("marketwide", "value", "industry", "indices", "etf", "country")
MAX_SITE_BYTES = 850 * 1024**2
MAX_FILE_BYTES = 90 * 1024**2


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
        if family == "indices" and not any(r.get("family") == "sp500" and r["date"] == target for r in latest):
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
