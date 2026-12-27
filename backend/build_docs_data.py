from __future__ import annotations

import argparse
import hashlib
import os
import json
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

from backend.snapshot_store import file_sha256, MIN_ROWS, validate_raw
from backend.validate_daily_snapshot import find_derived
from backend.country_region_cleaner import clean_country_region_df


REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data"
DOCS_DIR = REPO / "docs"
DOCS_DATA = DOCS_DIR / "data"
DOWNLOADS = DOCS_DATA / "downloads"
RAW_DOWNLOADS = DOWNLOADS / "raw_snapshots"
FAMILY_DOWNLOADS = DOWNLOADS / "families"

SNAPSHOT_RE = re.compile(
    r"^icc_live_(?P<universe>[A-Za-z0-9_]+)_(?P<year>\d{4})_(?P<mmdd>\d{4})(?:_r(?P<rerun>\d+))?\.csv$"
)

INDEX_UNIVERSES = ["sp500", "sp100", "dow30", "ndx100", "sp400", "sp600", "sp1500", "rut1000"]
FAMILY_ORDER = ["marketwide", "value", "industry", "indices", "etf", "country"]

FAMILY_LABELS = {
    "marketwide": "Marketwide ICC",
    "value": "Value premium ICC",
    "industry": "Industry ICC",
    "indices": "Index ICC",
    "etf": "ETF ICC",
    "country": "Country / Region Level ICC",
}

FAMILY_NOTES = {
    "marketwide": "All U.S. market and S&P 500 aggregate ICC series.",
    "value": "Value, growth, and implied value premium series built from firm-level ICC snapshots.",
    "industry": "Industry-level ICC series aggregated from the all-market firm-level ICC panel.",
    "indices": "Index-level ICC series aggregated from available index constituent snapshots.",
    "etf": "ETF ICC from online ETF holdings matched to firm-level ICC snapshots. History starts when archiving begins.",
    "country": "Country / Region Level ICC from ADR and foreign-listing top-N composites. History starts when archiving begins.",
}


@dataclass
class Snapshot:
    path: Path
    universe: str
    date: str
    yyyymm: str
    year: str
    month: str
    rerun: int
    df: pd.DataFrame


def snapshot_method(snap: Snapshot) -> str:
    """Describe original ICC snapshots separately from yfinance backcasts."""
    df = snap.df
    if "data_status" not in df.columns:
        return "ICC calculation"
    status = df["data_status"].fillna("").astype(str)
    if not status.eq("reconstructed_backcast").all():
        return "ICC calculation" if not status.ne("").any() else "Mixed source methods"
    seed_dates = sorted(
        df.get("fundamentals_asof", pd.Series(dtype=str))
        .dropna()
        .astype(str)
        .unique()
    )
    seed_label = seed_dates[0] if len(seed_dates) == 1 else "multiple seed dates"
    seed_ages = pd.to_numeric(
        df.get("seed_age_sessions", pd.Series(dtype=float)),
        errors="coerce",
    ).dropna()
    age_label = (
        f"; seed age {int(seed_ages.max())} NYSE sessions"
        if not seed_ages.empty
        else ""
    )
    return f"YFinance historical-close backcast; frozen fundamentals as of {seed_label}{age_label}"


def ensure_dirs() -> None:
    """Create docs data and download directories."""
    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    RAW_DOWNLOADS.mkdir(parents=True, exist_ok=True)
    FAMILY_DOWNLOADS.mkdir(parents=True, exist_ok=True)


def drop_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate column names while keeping the first occurrence."""
    if df.empty:
        return df.copy()
    return df.loc[:, ~pd.Index(df.columns).duplicated()].copy()


def unique_keep_order(cols: list[str]) -> list[str]:
    """Return unique column names while preserving order."""
    out: list[str] = []
    seen: set[str] = set()
    for c in cols:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out


def json_safe(obj: Any) -> Any:
    """Convert numpy/pandas values and non-finite floats into strict JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return x if np.isfinite(x) else None
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return obj


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write strict JSON without NaN values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, indent=2, allow_nan=False)


def parse_snapshot_path(path: Path) -> dict[str, Any] | None:
    """Parse standard raw ICC snapshot filenames."""
    m = SNAPSHOT_RE.match(path.name)
    if not m:
        return None
    year = m.group("year")
    mmdd = m.group("mmdd")
    month = mmdd[:2]
    day = mmdd[2:]
    return {
        "universe": m.group("universe"),
        "year": year,
        "month": month,
        "day": day,
        "yyyymm": f"{year}{month}",
        "date": f"{year}-{month}-{day}",
        "rerun": int(m.group("rerun") or 0),
    }


def load_snapshot(path: Path, *, expected_date: str | None = None) -> pd.DataFrame:
    """Load and normalize one raw ICC snapshot."""
    if path.stat().st_size <= 0:
        raise EmptyDataError(f"Empty file: {path}")
    df = pd.read_csv(path)
    if df.empty or len(df.columns) == 0:
        raise EmptyDataError(f"No rows or columns: {path}")
    df = drop_duplicate_columns(df)
    df.columns = [str(c).strip() for c in df.columns]
    required = {"ticker", "mktcap", "ICC", "date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns {sorted(missing)} in {path}")
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip().str.replace(".", "-", regex=False)
    df["mktcap"] = pd.to_numeric(df["mktcap"], errors="coerce")
    df["ICC"] = pd.to_numeric(df["ICC"], errors="coerce")
    df["bm"] = pd.to_numeric(df["bm"], errors="coerce") if "bm" in df.columns else np.nan
    if "sector" not in df.columns:
        df["sector"] = "Unknown"
    if "name" not in df.columns:
        df["name"] = ""
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    meta = parse_snapshot_path(path)
    expected = expected_date or (meta["date"] if meta else None)
    if expected and (df["date"].isna().any() or set(df["date"]) != {expected}):
        raise ValueError(f"Mixed or mismatched snapshot dates in {path}")
    df = df[
        df["ticker"].notna()
        & df["date"].notna()
        & df["mktcap"].notna()
        & df["ICC"].notna()
        & np.isfinite(df["mktcap"])
        & np.isfinite(df["ICC"])
        & (df["mktcap"] > 0)
    ].copy()
    if df.empty:
        raise ValueError(f"Cleaned snapshot is empty: {path}")
    return df.reset_index(drop=True)



def validate_yfinance_backcast(
    df: pd.DataFrame,
    path: Path,
    universe: str,
    actual_date: str,
    legacy_record: dict[str, Any] | None = None,
) -> bool:
    """Validate new backcasts, or verify legacy backcasts against immutable seed records."""
    if "data_status" not in df.columns:
        return False
    status = df["data_status"].fillna("").astype(str).str.strip()
    tagged = status.eq("reconstructed_backcast")
    if not tagged.any():
        return False
    if not tagged.all():
        raise ValueError(f"Mixed source status in reconstructed backcast: {path}")

    required = {
        "reconstruction_type",
        "price_source",
        "fundamentals_asof",
        "membership_asof",
        "source_snapshot",
        "source_icc_method",
        "reconstruction_note",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Backcast is missing provenance columns {sorted(missing)}: {path}")

    for column, expected in {
        "reconstruction_type": "historical_price_plus_frozen_seed_fundamentals",
        "price_source": "yfinance:daily_close",
    }.items():
        values = set(df[column].fillna("").astype(str).str.strip())
        if values != {expected}:
            raise ValueError(f"Unexpected {column} in backcast {path}: {sorted(values)}")

    def one_value(column: str) -> str:
        values = {
            value
            for value in df[column].dropna().astype(str).str.strip().unique()
            if value
        }
        if len(values) != 1:
            raise ValueError(f"Expected one {column} value in backcast {path}, got {sorted(values)}")
        return next(iter(values))

    seed_date = one_value("fundamentals_asof")
    membership_date = one_value("membership_asof")
    if (
        not re.fullmatch(r"\d{4}-\d{2}-\d{2}", seed_date)
        or membership_date != seed_date
        or seed_date >= actual_date
    ):
        raise ValueError(f"Invalid frozen seed dates in backcast {path}")

    relative = path.relative_to(REPO).as_posix()
    source_snapshot = one_value("source_snapshot")
    seed_path = (REPO / source_snapshot).resolve()
    data_root = DATA_DIR.resolve()
    if not seed_path.is_relative_to(data_root) or seed_path == path.resolve():
        raise ValueError(f"Backcast seed path is outside the raw data archive: {path}")
    seed_meta = parse_snapshot_path(seed_path)
    if (
        not seed_path.is_file()
        or seed_meta is None
        or seed_meta["universe"] != universe
        or seed_meta["date"] != seed_date
    ):
        raise ValueError(f"Backcast seed snapshot is missing or mismatched: {source_snapshot}")

    def verify_frozen_seed_snapshot() -> None:
        """Allow old rows without seed-age metadata only when their seed is immutable."""
        legacy_path = REPO / "config" / "legacy_snapshot_manifest.json"
        if not legacy_path.is_file():
            raise ValueError(f"Missing frozen seed manifest for legacy backcast: {path}")
        legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
        frozen = {item["path"]: item for item in legacy.get("snapshots", [])}
        seed_record = frozen.get(source_snapshot)
        if (
            not seed_record
            or str(seed_record.get("universe") or "").lower() != universe
            or seed_record.get("date") != seed_date
        ):
            raise ValueError(f"Legacy backcast seed is not pinned in the immutable source manifest: {source_snapshot}")
        blob = seed_path.read_bytes()
        git_blob_sha = hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
        if git_blob_sha != seed_record.get("git_blob_sha"):
            raise ValueError(f"Legacy backcast seed SHA-1 does not match immutable source manifest: {source_snapshot}")
        seed_df = load_snapshot(seed_path, expected_date=seed_date)
        if len(seed_df) != int(seed_record.get("n_firms", -1)):
            raise ValueError(f"Legacy backcast seed firm count changed: {source_snapshot}")

    age_value = None
    if "seed_age_sessions" in df.columns:
        ages = pd.to_numeric(df["seed_age_sessions"], errors="coerce")
        if ages.isna().any() or (ages < 1).any() or ages.nunique() != 1:
            raise ValueError(f"Invalid or inconsistent seed age in backcast {path}")
        age_value = int(ages.iloc[0])
    else:
        # First-generation backcasts may lack seed_age_sessions. If the backcast
        # itself was previously published, its immutable SHA-256 is sufficient;
        # otherwise its seed must be pinned by the immutable raw-source manifest.
        if legacy_record:
            if (
                legacy_record.get("data_status") != "reconstructed_backcast"
                or legacy_record.get("source_file") != relative
                or str(legacy_record.get("universe") or "").lower() != universe
                or legacy_record.get("date") != actual_date
                or legacy_record.get("fundamentals_asof") != seed_date
                or legacy_record.get("membership_asof") != membership_date
                or legacy_record.get("seed_age_sessions") not in (None, "")
            ):
                raise ValueError(f"Legacy source manifest metadata does not match backcast: {path}")
            expected_sha = str(legacy_record.get("sha256") or "")
            actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if not expected_sha or actual_sha != expected_sha:
                raise ValueError(f"Legacy backcast SHA-256 does not match published source manifest: {path}")
        else:
            verify_frozen_seed_snapshot()

    if legacy_record:
        if (
            legacy_record.get("data_status") != "reconstructed_backcast"
            or legacy_record.get("source_file") != relative
            or str(legacy_record.get("universe") or "").lower() != universe
            or legacy_record.get("date") != actual_date
        ):
            raise ValueError(f"Published backcast identity changed: {path}")
        expected_sha = str(legacy_record.get("sha256") or "")
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(f"Published backcast SHA-256 changed: {path}")
        if age_value is not None and legacy_record.get("seed_age_sessions") not in (None, "", age_value):
            raise ValueError(f"Published backcast seed age changed: {path}")

    for column in ("source_icc_method", "reconstruction_note"):
        if df[column].fillna("").astype(str).str.strip().eq("").any():
            raise ValueError(f"Backcast has empty {column} values: {path}")

    minimum_rows = max(1, int(np.ceil(MIN_ROWS.get(universe, 1) * 0.80)))
    if len(df) < minimum_rows:
        raise ValueError(
            f"Backcast has {len(df)} rows; requires at least {minimum_rows} for {universe}: {path}"
        )
    return True


def discover_snapshots() -> list[Snapshot]:
    """Freeze published source choices, and strictly validate new daily snapshots."""
    manifest_path = REPO / "config" / "legacy_snapshot_manifest.json"
    legacy = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    frozen = {item["path"]: item for item in legacy.get("snapshots", [])}
    cutoff = legacy.get("cutoff_date", "")
    target = os.environ.get("ICC_ASOF_DATE")
    previous_manifest_path = REPO / "docs" / "data" / "source_manifest.json"
    previous_backcasts: dict[str, dict[str, Any]] = {}
    if previous_manifest_path.is_file():
        previous_manifest = json.loads(previous_manifest_path.read_text(encoding="utf-8"))
        previous_backcasts = {
            str(item["source_file"]): item
            for item in previous_manifest.get("raw", [])
            if item.get("data_status") == "reconstructed_backcast" and item.get("source_file")
        }
    candidates: list[tuple[tuple[str, str, int, str], Snapshot]] = []
    seen = set()
    for path in DATA_DIR.glob("*/*.csv"):
        meta = parse_snapshot_path(path)
        if meta is None:
            continue
        relative = path.relative_to(REPO).as_posix()
        entry = frozen.get(relative)
        actual_date = entry["date"] if entry else meta["date"]
        if target and actual_date > target:
            continue
        if entry:
            blob = path.read_bytes()
            digest = hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
            if digest != entry["git_blob_sha"]:
                raise ValueError(f"Published historical source changed: {relative}")
            if meta["date"] != actual_date:
                print(f"[legacy] filename date {meta['date']} differs from published row date {actual_date}: {relative}")
        backcast_candidate = False
        try:
            df = load_snapshot(path, expected_date=actual_date)
            backcast_candidate = (
                "data_status" in df.columns
                and df["data_status"].fillna("").astype(str).str.strip().eq("reconstructed_backcast").any()
            )
            is_backcast = validate_yfinance_backcast(
                df, path, meta["universe"], actual_date, previous_backcasts.get(relative)
            )
            if not entry and cutoff and actual_date <= cutoff and not is_backcast:
                # Keep the legacy freeze for unverified historical revisions,
                # but allow explicitly audited yfinance backcasts.
                continue
            if entry and len(df) != entry["n_firms"]:
                raise ValueError(f"Published historical firm count changed for {relative}")
            if not entry and meta["date"] == target and meta["universe"] in MIN_ROWS:
                df = validate_raw(df, actual_date, min_rows=MIN_ROWS[meta["universe"]])
        except Exception as exc:
            if entry or backcast_candidate:
                raise RuntimeError(f"Unable to reproduce frozen or reconstructed historical source {relative}") from exc
            print(f"[build_docs_data] skip invalid raw snapshot {path}: {type(exc).__name__}: {exc}")
            continue
        seen.add(relative)
        core_columns = ["ticker", "date", "mktcap", "ICC", "bm", "sector"]
        audit_columns = [
            "icc_method", "data_status", "reconstruction_type", "price_source",
            "fundamentals_asof", "membership_asof", "seed_age_sessions", "source_snapshot",
            "source_icc_method", "g2_defaulted", "reconstruction_note",
        ]
        keep_columns = [column for column in core_columns + audit_columns if column in df.columns]
        df = df[keep_columns].copy()
        df["sector"] = df["sector"].astype("category")
        snap = Snapshot(path, meta["universe"], actual_date, actual_date[:7].replace("-", ""), actual_date[:4], actual_date[5:7], int(meta["rerun"]), df)
        candidates.append(((snap.universe, snap.date, snap.rerun, snap.path.name), snap))
    missing = {path for path, entry in frozen.items() if not target or entry["date"] <= target} - seen
    if missing:
        raise RuntimeError(f"Missing {len(missing)} frozen historical source files; examples={sorted(missing)[:5]}")
    candidates.sort(key=lambda x: x[0])
    latest: dict[tuple[str, str], Snapshot] = {}
    for _key, snap in candidates:
        latest[(snap.universe, snap.date)] = snap
    return sorted(latest.values(), key=lambda s: (s.universe, s.date, s.rerun, s.path.name))


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    """Compute a finite positive-weight weighted mean."""
    mask = values.notna() & weights.notna() & np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if mask.sum() == 0:
        return np.nan
    return float(np.average(values[mask], weights=weights[mask]))


def latest_by_group(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Return latest row overall or latest row per group."""
    df = drop_duplicate_columns(df)
    if df.empty:
        return df.copy()
    x = df.sort_values("date").copy()
    group_cols = [c for c in group_cols if c in x.columns]
    if not group_cols:
        return x.tail(1).reset_index(drop=True)
    idx = x.groupby(group_cols, dropna=False)["date"].idxmax()
    return x.loc[idx].sort_values(group_cols).reset_index(drop=True)


def month_end_rows(df: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    """Create monthly observations by keeping the latest daily row in each month/group."""
    df = drop_duplicate_columns(df)
    if df.empty or "date" not in df.columns:
        return pd.DataFrame()
    group_cols = [c for c in group_cols if c in df.columns]
    value_cols = [c for c in value_cols if c in df.columns and c not in set(group_cols + ["date", "month"])]
    x = df.copy()
    x["month"] = x["date"].astype(str).str.slice(0, 7)
    x = x.sort_values("date")
    if group_cols:
        idx = x.groupby(group_cols + ["month"], dropna=False)["date"].idxmax()
        sort_cols = group_cols + ["month"]
    else:
        idx = x.groupby(["month"], dropna=False)["date"].idxmax()
        sort_cols = ["month"]
    out = x.loc[idx].copy().sort_values(sort_cols)
    out = out.rename(columns={"date": "month_end_date"})
    keep = unique_keep_order(group_cols + ["month", "month_end_date"] + value_cols)
    keep = [c for c in keep if c in out.columns]
    return drop_duplicate_columns(out[keep]).reset_index(drop=True)


def build_marketwide(snapshots: list[Snapshot]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build marketwide daily/monthly/latest tables."""
    rows = []
    for snap in snapshots:
        if snap.universe not in {"usall", "sp500"}:
            continue
        family = "all_market" if snap.universe == "usall" else "sp500"
        df = snap.df
        rows.append({"date": snap.date, "family": family, "daily_icc": weighted_mean(df["ICC"], df["mktcap"]), "ew_icc": float(df["ICC"].mean()), "n_firms": int(len(df)), "method": snapshot_method(snap), "source_file": str(snap.path.relative_to(REPO))})
    daily = pd.DataFrame(rows).sort_values(["family", "date"]).reset_index(drop=True) if rows else pd.DataFrame()
    monthly = month_end_rows(daily, ["family"], ["daily_icc", "ew_icc", "n_firms", "method", "source_file"]) if not daily.empty else pd.DataFrame()
    latest = latest_by_group(daily, ["family"])
    return latest, daily, monthly


def build_value(snapshots: list[Snapshot]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build value/growth/IVP daily/monthly/latest tables from usall snapshots."""
    rows = []
    for snap in snapshots:
        if snap.universe != "usall":
            continue
        df = snap.df.copy()
        df = df[df["bm"].notna() & np.isfinite(df["bm"]) & (df["bm"] > 0) & df["ICC"].notna()].copy()
        if df.empty:
            continue
        lo, hi = df["ICC"].quantile(0.005), df["ICC"].quantile(0.995)
        df = df[(df["ICC"] >= lo) & (df["ICC"] <= hi)].copy()
        if df.empty:
            continue
        size_median = df["mktcap"].median()
        bm30, bm70 = df["bm"].quantile(0.30), df["bm"].quantile(0.70)
        df["size_bucket"] = np.where(df["mktcap"] <= size_median, "S", "B")
        if bm30 == bm70:
            df["bm_bucket"] = np.where(df["bm"] <= bm30, "L", "H")
        else:
            df["bm_bucket"] = pd.cut(df["bm"], bins=[-np.inf, bm30, bm70, np.inf], labels=["L", "M", "H"], include_lowest=True).astype(str)
        df["portfolio"] = df["size_bucket"] + "/" + df["bm_bucket"]
        d = {p: weighted_mean(g["ICC"], g["mktcap"]) for p, g in df.groupby("portfolio")}
        growth = float((d["S/L"] + d["B/L"]) / 2.0) if pd.notna(d.get("S/L")) and pd.notna(d.get("B/L")) else np.nan
        value = float((d["S/H"] + d["B/H"]) / 2.0) if pd.notna(d.get("S/H")) and pd.notna(d.get("B/H")) else np.nan
        ivp = value - growth if pd.notna(value) and pd.notna(growth) else np.nan
        rows.append({"date": snap.date, "value_icc": value, "growth_icc": growth, "ivp": ivp, "n_firms": int(len(df)), "method": snapshot_method(snap), "source_file": str(snap.path.relative_to(REPO))})
    daily = pd.DataFrame(rows).sort_values("date").reset_index(drop=True) if rows else pd.DataFrame()
    monthly = month_end_rows(daily, [], ["value_icc", "growth_icc", "ivp", "n_firms", "method", "source_file"]) if not daily.empty else pd.DataFrame()
    latest = latest_by_group(daily, [])
    return latest, daily, monthly


def build_industry(snapshots: list[Snapshot]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build industry daily/monthly/latest tables from usall snapshots."""
    rows = []
    for snap in snapshots:
        if snap.universe != "usall":
            continue
        df = snap.df.copy()
        df["sector"] = df["sector"].astype("string").fillna("Unknown")
        for sector, g in df.groupby("sector", dropna=False):
            rows.append({"date": snap.date, "group": sector, "daily_icc": weighted_mean(g["ICC"], g["mktcap"]), "ew_icc": float(g["ICC"].mean()), "n_firms": int(len(g)), "method": snapshot_method(snap), "source_file": str(snap.path.relative_to(REPO))})
    daily = pd.DataFrame(rows).sort_values(["group", "date"]).reset_index(drop=True) if rows else pd.DataFrame()
    monthly = month_end_rows(daily, ["group"], ["daily_icc", "ew_icc", "n_firms", "method", "source_file"]) if not daily.empty else pd.DataFrame()
    latest = latest_by_group(daily[daily["date"] == daily["date"].max()], ["group"]) if not daily.empty else daily
    return latest, daily, monthly


def build_indices(snapshots: list[Snapshot]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build index daily/monthly/latest tables from index snapshots."""
    rows = []
    for snap in snapshots:
        if snap.universe not in INDEX_UNIVERSES:
            continue
        df = snap.df
        rows.append({"date": snap.date, "family": snap.universe, "daily_icc": weighted_mean(df["ICC"], df["mktcap"]), "ew_icc": float(df["ICC"].mean()), "n_firms": int(len(df)), "method": snapshot_method(snap), "source_file": str(snap.path.relative_to(REPO))})
    daily = pd.DataFrame(rows).sort_values(["family", "date"]).reset_index(drop=True) if rows else pd.DataFrame()
    monthly = month_end_rows(daily, ["family"], ["daily_icc", "ew_icc", "n_firms", "method", "source_file"]) if not daily.empty else pd.DataFrame()
    latest = latest_by_group(daily, ["family"])
    return latest, daily, monthly


def read_derived_family(kind: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read archived derived ETF/Country files if they exist."""
    root = DATA_DIR / "derived" / ("etf" if kind == "etf" else "country_adr")
    files = sorted(root.glob("*/*.csv")) if root.exists() else []
    files = [p for p in files if "constituents" not in p.name and "member" not in p.name]
    target = os.environ.get("ICC_ASOF_DATE")
    selected = find_derived(DATA_DIR, "etf" if kind == "etf" else "country_adr", target) if target else None
    frames = []
    for path in files:
        try:
            if path.stat().st_size <= 0:
                continue
            df = pd.read_csv(path)
            if df.empty:
                continue
            df = drop_duplicate_columns(df)
            expected = re.fullmatch(r"(?:etf|country_adr)_icc_(\d{4})_(\d{2})_?(\d{2})\.csv", path.name)
            if not expected:
                continue
            day = "-".join(expected.groups())
            if target and day == target and (not selected or path != selected[0]):
                continue
            if "date" not in df or df["date"].isna().any() or set(df["date"].astype(str)) != {day}:
                print(f"[build_docs_data] skip mismatched derived dates {path}")
                continue
            df["source_file"] = str(path.relative_to(REPO))
            frames.append(df)
        except Exception as exc:
            print(f"[build_docs_data] skip derived {kind} file {path}: {type(exc).__name__}: {exc}")
    if not frames:
        cols = ["date", "ticker", "label", "icc", "coverage_weight", "method", "holding_source", "status"] if kind == "etf" else ["date", "country", "icc", "n_selected", "n_icc_available", "coverage_mktcap", "method", "status"]
        empty = pd.DataFrame(columns=cols)
        return empty, empty, empty
    daily = drop_duplicate_columns(pd.concat(frames, ignore_index=True))
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    daily = daily[daily["date"].notna()].copy()
    target = os.environ.get("ICC_ASOF_DATE")
    if target:
        daily = daily[daily["date"] <= target].copy()
    if kind == "etf":
        if "ticker" not in daily.columns and "symbol" in daily.columns:
            daily["ticker"] = daily["symbol"]
        group_cols = ["ticker"] if "ticker" in daily.columns else []
    else:
        if "country" not in daily.columns and "country_region" in daily.columns:
            daily["country"] = daily["country_region"]
        group_cols = ["country"] if "country" in daily.columns else []
    if group_cols:
        daily = daily.sort_values(group_cols + ["date", "source_file"], kind="stable").drop_duplicates(group_cols + ["date"], keep="last")
    else:
        daily = daily.sort_values("date").drop_duplicates(["date"], keep="last")
    if kind == "country":
        daily = clean_country_region_df(daily, drop_unavailable=False)
    value_cols = [c for c in daily.columns if c not in set(group_cols + ["date", "month"])]
    monthly = month_end_rows(daily, group_cols, value_cols)
    latest = latest_by_group(daily[daily["date"] == daily["date"].max()], group_cols)
    return latest, daily.reset_index(drop=True), monthly


def to_web_path(path: Path) -> str:
    """Convert a docs file path to a browser-relative path."""
    return "./" + path.relative_to(DOCS_DIR).as_posix()


def write_csv(path: Path, df: pd.DataFrame) -> str:
    """Write CSV and return a browser-relative download path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = drop_duplicate_columns(df)
    df.to_csv(path, index=False)
    return to_web_path(path)


def make_zip(zip_path: Path, files: list[Path], *, max_bytes: int | None = None) -> str | None:
    """Stable ZIP bytes; never commit a GitHub-rejected oversized annual file."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    stamp = zip_path.with_suffix(".zip.inputs.sha256")
    digest = hashlib.sha256("\n".join(f"{p.name}:{file_sha256(p)}" for p in sorted(files, key=lambda p: p.name)).encode()).hexdigest()
    if stamp.is_file():
        cached = stamp.read_text().strip()
        if cached == digest and zip_path.is_file() and (max_bytes is None or zip_path.stat().st_size <= max_bytes):
            return to_web_path(zip_path)
        if cached == "oversize:" + digest and max_bytes is not None and not zip_path.exists():
            return None
    tmp = zip_path.with_suffix(".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(files, key=lambda p: p.name):
                if not f.is_file():
                    raise FileNotFoundError(f)
                info = zipfile.ZipInfo(f.name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                with f.open("rb") as input_file, zf.open(info, "w") as target:
                    shutil.copyfileobj(input_file, target)
        if max_bytes is not None and tmp.stat().st_size > max_bytes:
            zip_path.unlink(missing_ok=True)
            stamp.write_text("oversize:" + digest + "\n")
            return None
        tmp.replace(zip_path)
        stamp.write_text(digest + "\n")
        return to_web_path(zip_path)
    finally:
        tmp.unlink(missing_ok=True)


def build_family_time_tree(family: str, daily: pd.DataFrame) -> list[dict[str, Any]]:
    """Create year/month/day per-family archive files and zip archives."""
    daily = drop_duplicate_columns(daily)
    if daily.empty or "date" not in daily.columns:
        return []
    x = daily.copy()
    x["year"] = x["date"].astype(str).str.slice(0, 4)
    x["month"] = x["date"].astype(str).str.slice(5, 7)
    base = FAMILY_DOWNLOADS / family / "archive"
    years = []
    for year in sorted(x["year"].dropna().unique(), reverse=True):
        year_df = x[x["year"] == year].copy()
        year_files = []
        months = []
        for month in sorted(year_df["month"].dropna().unique(), reverse=True):
            month_df = year_df[year_df["month"] == month].copy()
            month_dir = base / str(year) / str(month)
            month_files = []
            days = []
            for date in sorted(month_df["date"].dropna().unique(), reverse=True):
                day_df = month_df[month_df["date"] == date].copy()
                day_path = month_dir / f"{family}_{date}.csv"
                write_csv(day_path, day_df.drop(columns=["year", "month"], errors="ignore"))
                month_files.append(day_path)
                year_files.append(day_path)
                days.append({"date": date, "n_rows": int(len(day_df)), "csv": to_web_path(day_path)})
            months.append({"month": f"{year}-{month}", "n_files": len(month_files), "download_all_zip": make_zip(base / str(year) / f"{family}_{year}_{month}_all.zip", month_files), "days": days})
        years.append({"year": str(year), "n_files": len(year_files), "download_all_zip": make_zip(base / f"{family}_{year}_all.zip", year_files), "months": months})
    return years


def build_family_downloads(family: str, latest: pd.DataFrame, daily: pd.DataFrame, monthly: pd.DataFrame) -> dict[str, Any]:
    """Write standard family downloads and return catalog metadata."""
    base = FAMILY_DOWNLOADS / family
    latest_path = base / f"{family}_latest.csv"
    daily_path = base / f"{family}_daily_history.csv"
    monthly_path = base / f"{family}_monthly_history.csv"
    latest_web = write_csv(latest_path, latest)
    daily_web = write_csv(daily_path, daily)
    monthly_web = write_csv(monthly_path, monthly)
    all_zip = make_zip(base / f"{family}_all.zip", [latest_path, daily_path, monthly_path])
    return {"family": family, "label": FAMILY_LABELS[family], "note": FAMILY_NOTES[family], "latest_csv": latest_web, "daily_history_csv": daily_web, "monthly_history_csv": monthly_web, "all_zip": all_zip, "tree": build_family_time_tree(family, daily)}


def copy_raw_snapshots(snapshots: list[Snapshot]) -> list[dict[str, Any]]:
    """Raw file links use an immutable source commit; no duplicate CSVs in Pages."""
    records = []
    commit = os.environ.get("ICC_SOURCE_COMMIT", "")
    repo = os.environ.get("GITHUB_REPOSITORY", "StevenFinch/Live-ICC-data")
    if commit and not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected a full source commit SHA")
    for snap in snapshots:
        group = "usall" if snap.universe == "usall" else "sp500" if snap.universe == "sp500" else "other_indices"
        source = snap.path.relative_to(REPO).as_posix()
        if commit:
            csv_url = f"https://raw.githubusercontent.com/{repo}/{commit}/{source}"
        else:
            out_path = RAW_DOWNLOADS / group / snap.year / snap.month / snap.path.name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(snap.path, out_path)
            csv_url = to_web_path(out_path)
        records.append({
            "raw_group": group,
            "date": snap.date,
            "year": snap.year,
            "month": snap.month,
            "universe": snap.universe,
            "n_firms": int(len(snap.df)),
            "csv": csv_url,
            "source_file": source,
            "sha256": file_sha256(snap.path),
            "filename_date": parse_snapshot_path(snap.path)["date"],
            "method": snapshot_method(snap),
            "data_status": (
                str(snap.df["data_status"].iloc[0])
                if "data_status" in snap.df.columns and not snap.df.empty
                else "original"
            ),
            "fundamentals_asof": (
                str(snap.df["fundamentals_asof"].dropna().iloc[0])
                if "fundamentals_asof" in snap.df.columns and snap.df["fundamentals_asof"].notna().any()
                else ""
            ),
            "membership_asof": (
                str(snap.df["membership_asof"].dropna().iloc[0])
                if "membership_asof" in snap.df.columns and snap.df["membership_asof"].notna().any()
                else ""
            ),
            "seed_age_sessions": (
                int(pd.to_numeric(snap.df["seed_age_sessions"], errors="coerce").dropna().max())
                if "seed_age_sessions" in snap.df.columns
                and pd.to_numeric(snap.df["seed_age_sessions"], errors="coerce").notna().any()
                else None
            ),
        })
    return records


def build_raw_tree(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Build monthly ZIPs from canonical raw files; omit duplicate annual bundles."""
    result = {}
    for group in ["usall", "sp500", "other_indices"]:
        group_records = [r for r in records if r["raw_group"] == group]
        archive_dir = RAW_DOWNLOADS / group
        # Remove annual bundles from earlier builds. Every file remains available
        # through its immutable per-file URL and the smaller monthly ZIPs.
        for old in archive_dir.glob(f"raw_{group}_????_all.zip*"):
            if old.is_file():
                old.unlink()
        years = []
        for year in sorted({r["year"] for r in group_records}, reverse=True):
            year_records = [r for r in group_records if r["year"] == year]
            months = []
            for month in sorted({r["month"] for r in year_records}, reverse=True):
                month_records = [r for r in year_records if r["month"] == month]
                month_files = [REPO / r["source_file"] for r in month_records]
                months.append({"month": f"{year}-{month}", "n_files": len(month_records), "download_all_zip": make_zip(archive_dir / year / f"raw_{group}_{year}_{month}_all.zip", month_files, max_bytes=80 * 1024**2), "days": sorted(month_records, key=lambda r: (r["date"], r["universe"]), reverse=True)})
            years.append({"year": year, "n_files": len(year_records), "download_all_zip": None, "months": months})
        result[group] = {"label": {"usall": "All-market raw snapshots", "sp500": "S&P 500 raw snapshots", "other_indices": "Other index raw snapshots"}[group], "years": years}
    return result


def trim_display_months(df: pd.DataFrame, group_col: str | None = None, n: int = 3) -> pd.DataFrame:
    """Keep last n monthly rows overall or per group for page display."""
    df = drop_duplicate_columns(df)
    if df.empty:
        return df.copy()
    sort_col = "month_end_date" if "month_end_date" in df.columns else "date"
    if group_col and group_col in df.columns:
        out = df.sort_values(sort_col, ascending=False).groupby(group_col, dropna=False).head(n).sort_values([group_col, sort_col], ascending=[True, False]).reset_index(drop=True)
        return drop_duplicate_columns(out)
    return drop_duplicate_columns(df.sort_values(sort_col, ascending=False).head(n).reset_index(drop=True))


def build_trend_payload(family: str, daily: pd.DataFrame) -> dict[str, Any]:
    """Serialize the full daily history into compact, chart-ready observations."""
    daily = drop_duplicate_columns(daily)
    if daily.empty or "date" not in daily.columns:
        return {"series": [], "rows": [], "metric_label": "ICC"}

    group_columns = {
        "marketwide": "family",
        "industry": "group",
        "indices": "family",
        "etf": "ticker",
        "country": "country",
    }
    metric_specs = {
        "marketwide": [("daily_icc", "ICC")],
        "value": [
            ("value_icc", "ICC"),
            ("growth_icc", "ICC"),
            ("ivp", "IVP"),
        ],
        "industry": [("daily_icc", "ICC")],
        "indices": [("daily_icc", "ICC")],
        "etf": [("icc", "ICC")],
        "country": [("icc", "ICC")],
    }
    if family not in metric_specs:
        raise ValueError(f"Unknown ICC trend family: {family}")

    group_column = group_columns.get(family)
    rows: list[list[Any]] = []
    for record in daily.to_dict(orient="records"):
        date_value = record.get("date")
        if date_value is None or pd.isna(date_value):
            continue
        date = str(date_value)[:10]
        if len(date) != 10:
            continue
        for value_column, metric_label in metric_specs[family]:
            if value_column not in record:
                continue
            value = pd.to_numeric(pd.Series([record.get(value_column)]), errors="coerce").iloc[0]
            if pd.isna(value) or not np.isfinite(float(value)):
                continue
            if family == "value":
                series = {
                    "value_icc": "Value ICC",
                    "growth_icc": "Growth ICC",
                    "ivp": "IVP",
                }[value_column]
            else:
                series = str(record.get(group_column, "")).strip() if group_column else family
            if not series:
                continue
            method = str(record.get("method") or "ICC calculation")
            rows.append([date, series, float(value), method, metric_label])

    rows.sort(key=lambda row: (row[0], row[1]))
    series_names = sorted({row[1] for row in rows})
    return {
        "series": series_names,
        "rows": rows,
        "metric_label": "ICC and IVP" if family == "value" else "ICC",
        "date_start": rows[0][0] if rows else None,
        "date_end": rows[-1][0] if rows else None,
        "observation_count": len(rows),
    }


def write_family_json(family: str, latest: pd.DataFrame, daily: pd.DataFrame, monthly: pd.DataFrame, downloads: dict[str, Any]) -> None:
    """Write page JSON for one family."""
    group_map = {"marketwide": "family", "industry": "group", "indices": "family", "etf": "ticker", "country": "country"}
    latest = drop_duplicate_columns(latest)
    daily = drop_duplicate_columns(daily)
    monthly = drop_duplicate_columns(monthly)
    display_monthly = trim_display_months(monthly, group_map.get(family), 3)
    trend = build_trend_payload(family, daily)
    write_json(DOCS_DATA / f"{family}.json", {"family": family, "label": FAMILY_LABELS[family], "note": FAMILY_NOTES[family], "latest": latest.to_dict(orient="records"), "monthly": display_monthly.to_dict(orient="records"), "trend": trend, "downloads": downloads})


def write_legacy_compatibility_files(
    docs_data: Path,
    asof_date: str,
    market: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    indices: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    family_catalog: dict[str, dict[str, Any]],
    raw_records: list[dict[str, Any]],
) -> None:
    """Keep legacy JSON consumers in sync with the canonical family datasets."""
    def frame_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return drop_duplicate_columns(frame).to_dict(orient="records")

    def legacy_downloads(family: str) -> dict[str, Any]:
        item = family_catalog[family]
        return {
            "latest": item["latest_csv"],
            "daily": item["daily_history_csv"],
            "monthly": item["monthly_history_csv"],
            "zip": item["all_zip"],
        }

    market_latest, market_daily, market_monthly = market
    index_latest, index_daily, index_monthly = indices
    write_json(docs_data / "market_icc.json", {
        "latest": frame_records(market_latest),
        "daily": frame_records(market_daily),
        "monthly": frame_records(market_monthly),
        "downloads": legacy_downloads("marketwide"),
    })
    write_json(docs_data / "index_icc.json", {
        "latest": frame_records(index_latest),
        "daily": frame_records(index_daily),
        "monthly": frame_records(index_monthly),
        "downloads": legacy_downloads("indices"),
    })

    legacy_rows = [{
        "date": record["date"],
        "yyyymm": f'{record["year"]}{record["month"]}',
        "universe": record["universe"],
        "n_firms": record["n_firms"],
        "source_file": record["source_file"],
        "download_path": record["csv"],
    } for record in raw_records]
    legacy_rows.sort(key=lambda row: (row["date"], row["universe"], row["source_file"]))
    write_json(docs_data / "all_snapshot_files.json", {
        "asof_date": asof_date,
        "rows": legacy_rows,
    })


def build_overview_rows(
    family_data: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
) -> list[dict[str, Any]]:
    """Build an honest overview without treating one component as a family aggregate."""
    rows: list[dict[str, Any]] = []
    page_paths = {
        "marketwide": "./marketwide.html",
        "value": "./value.html",
        "industry": "./industry.html",
        "indices": "./indices.html",
        "etf": "./etf.html",
        "country": "./country.html",
    }

    def date_text(value: Any) -> str | None:
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        return str(value)[:10] if value is not None else None

    def add_months(row: dict[str, Any], monthly: pd.DataFrame, value_key: str) -> None:
        recent = trim_display_months(monthly, None, 3)
        for index in range(3):
            number = index + 1
            if index < len(recent):
                observation = recent.iloc[index]
                row[f"month_{number}_date"] = date_text(observation.get("month_end_date"))
                row[f"month_{number}_value"] = observation.get(value_key)
            else:
                row[f"month_{number}_date"] = None
                row[f"month_{number}_value"] = None

    # These are genuine aggregate series and may be compared directly.
    market_latest, _market_daily, market_monthly = family_data["marketwide"]
    for group in ("all_market", "sp500"):
        latest_group = market_latest[market_latest["family"] == group] if not market_latest.empty else market_latest
        if latest_group.empty:
            continue
        latest_row = latest_group.sort_values("date").iloc[-1].to_dict()
        monthly_group = market_monthly[market_monthly["family"] == group] if not market_monthly.empty else market_monthly
        row = {
            "dataset": "All market" if group == "all_market" else "S&P 500",
            "page_url": page_paths["marketwide"],
            "latest_date": date_text(latest_row.get("date")),
            "latest_value": latest_row.get("daily_icc"),
            "metric_label": "ICC",
            "series_count": 1,
            "series_label": "Aggregate series",
            "method": latest_row.get("method") or "ICC calculation",
        }
        add_months(row, monthly_group, "daily_icc")
        rows.append(row)

    # Value premium is a single portfolio spread, not an ICC level.
    value_latest, _value_daily, value_monthly = family_data["value"]
    if not value_latest.empty:
        latest_row = value_latest.sort_values("date").iloc[-1].to_dict()
        row = {
            "dataset": FAMILY_LABELS["value"],
            "page_url": page_paths["value"],
            "latest_date": date_text(latest_row.get("date")),
            "latest_value": latest_row.get("ivp"),
            "metric_label": "IVP",
            "series_count": 1,
            "series_label": "Aggregate spread",
            "method": latest_row.get("method") or "ICC calculation",
        }
        add_months(row, value_monthly, "ivp")
        rows.append(row)

    # These families contain multiple independent series. Do not display the
    # first sector/index/ETF/country row as if it were a family-wide aggregate.
    group_specs = {
        "industry": ("group", "sectors"),
        "indices": ("family", "indices"),
        "etf": ("ticker", "ETFs"),
        "country": ("country", "regions"),
    }
    for family in ("industry", "indices", "etf", "country"):
        latest, _daily, _monthly = family_data[family]
        if latest.empty or "date" not in latest.columns:
            continue
        group_col, noun = group_specs[family]
        latest_date = latest["date"].astype(str).max()
        series_count = int(latest[group_col].nunique(dropna=True)) if group_col in latest.columns else int(len(latest))
        row = {
            "dataset": FAMILY_LABELS[family],
            "page_url": page_paths[family],
            "latest_date": latest_date,
            "latest_value": None,
            "metric_label": "Multiple series",
            "series_count": series_count,
            "series_label": f"{series_count} {noun}",
            "method": "Per-series methodology; see dataset detail",
            "month_1_date": None,
            "month_1_value": None,
            "month_2_date": None,
            "month_2_value": None,
            "month_3_date": None,
            "month_3_value": None,
        }
        rows.append(row)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", default="usall")
    _args = parser.parse_args()
    ensure_dirs()
    if os.environ.get("ICC_SOURCE_COMMIT"):
        # Only generated website copies, never the canonical data/ archives.
        for name in ("raw", "zip", "zips"):
            shutil.rmtree(DOWNLOADS / name, ignore_errors=True)
        for path in RAW_DOWNLOADS.rglob("*.csv"):
            path.unlink()
    snapshots = discover_snapshots()
    target = os.environ.get("ICC_ASOF_DATE")
    if target:
        snapshots = [s for s in snapshots if s.date <= target]
    if not snapshots:
        raise RuntimeError("No valid raw ICC snapshots found under data/YYYYMM.")
    usall_snaps = [s for s in snapshots if s.universe == "usall"]
    if not usall_snaps:
        raise RuntimeError("No valid usall snapshot found.")
    latest_usall = sorted(usall_snaps, key=lambda s: s.date)[-1]
    if target and latest_usall.date != target:
        raise RuntimeError(f"Expected US-all date {target}, got {latest_usall.date}")
    latest_mkt, daily_mkt, monthly_mkt = build_marketwide(snapshots)
    latest_val, daily_val, monthly_val = build_value(snapshots)
    latest_ind, daily_ind, monthly_ind = build_industry(snapshots)
    latest_idx, daily_idx, monthly_idx = build_indices(snapshots)
    latest_etf, daily_etf, monthly_etf = read_derived_family("etf")
    latest_cty, daily_cty, monthly_cty = read_derived_family("country")
    family_data = {"marketwide": (latest_mkt, daily_mkt, monthly_mkt), "value": (latest_val, daily_val, monthly_val), "industry": (latest_ind, daily_ind, monthly_ind), "indices": (latest_idx, daily_idx, monthly_idx), "etf": (latest_etf, daily_etf, monthly_etf), "country": (latest_cty, daily_cty, monthly_cty)}
    family_catalog = {}
    for family in FAMILY_ORDER:
        latest, daily, monthly = family_data[family]
        downloads = build_family_downloads(family, latest, daily, monthly)
        family_catalog[family] = downloads
        write_family_json(family, latest, daily, monthly, downloads)
    raw_records = copy_raw_snapshots(snapshots)
    write_legacy_compatibility_files(
        DOCS_DATA,
        latest_usall.date,
        (latest_mkt, daily_mkt, monthly_mkt),
        (latest_idx, daily_idx, monthly_idx),
        family_catalog,
        raw_records,
    )
    raw_tree = build_raw_tree(raw_records)
    write_json(DOCS_DATA / "downloads_catalog.json", {"families": family_catalog, "raw_snapshots": raw_tree})
    derived_manifest = [{"source_file": p.relative_to(REPO).as_posix(), "sha256": file_sha256(p)} for p in sorted((DATA_DIR / "derived").glob("*/*/*.csv"))]
    write_json(DOCS_DATA / "source_manifest.json", {"asof_date": latest_usall.date, "source_commit": os.environ.get("ICC_SOURCE_COMMIT"), "raw": raw_records, "derived": derived_manifest})
    overview_rows = build_overview_rows(family_data)
    write_json(DOCS_DATA / "overview.json", {"title": "Live ICC data library", "rows": overview_rows, "trend": build_trend_payload("marketwide", daily_mkt), "families": family_catalog})
    print(f"[build_docs_data] valid raw snapshots = {len(snapshots)}")
    print("[build_docs_data] wrote JSON pages, organized downloads, and zip archives")


if __name__ == "__main__":
    main()

