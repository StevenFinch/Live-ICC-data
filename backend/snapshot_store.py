"""Point-in-time snapshot validation and immutable writes."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

RAW_RE = re.compile(r"^icc_live_(?P<universe>[A-Za-z0-9_]+)_(?P<year>\d{4})_(?P<mmdd>\d{4})(?:_r(?P<rerun>\d+))?\.csv$")
# Conservative minimums: the most recent healthy run had 3,920 US-all firms.
MIN_ROWS = {"usall": 1000, "sp500": 250, "sp100": 80, "dow30": 25, "ndx100": 80, "sp400": 300, "sp600": 450, "rut1000": 750}


def raw_meta(path: Path) -> dict | None:
    m = RAW_RE.fullmatch(path.name)
    if not m:
        return None
    year, mmdd = m["year"], m["mmdd"]
    try:
        day = date.fromisoformat(f"{year}-{mmdd[:2]}-{mmdd[2:]}")
    except ValueError:
        return None
    return {"universe": m["universe"], "date": day.isoformat(), "rerun": int(m["rerun"] or 0)}


def validate_raw(df: pd.DataFrame, asof: str, *, min_rows: int = 1) -> pd.DataFrame:
    required = {"ticker", "mktcap", "ICC", "date"}
    if not required.issubset(df):
        raise ValueError(f"Missing raw columns: {required - set(df)}")
    dates = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    if df.empty or dates.isna().any() or set(dates) != {asof}:
        raise ValueError(f"Expected exclusively {asof}, got {set(dates)}")
    out = df.copy()
    out["date"] = dates
    out["ticker"] = out["ticker"].astype("string").str.strip().str.upper().str.replace(".", "-", regex=False)
    for c in ("mktcap", "ICC"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    valid = out["ticker"].notna() & out["ticker"].ne("") & np.isfinite(out["ICC"]) & np.isfinite(out["mktcap"]) & (out["mktcap"] > 0)
    out = out.loc[valid].copy()
    if out["ticker"].duplicated().any():
        raise ValueError("Duplicate normalized raw tickers")
    if len(out) < min_rows:
        raise ValueError(f"Only {len(out)} usable rows; minimum is {min_rows}")
    return out.reset_index(drop=True)


def find_raw(root: Path, universe: str, asof: str, *, minimum: int | None = None):
    """Select the highest valid historical revision (never guess a different date)."""
    month = asof[:7].replace("-", "")
    candidates = []
    for path in (root / month).glob(f"icc_live_{universe}_*.csv"):
        m = raw_meta(path)
        if m and m["universe"] == universe and m["date"] == asof:
            candidates.append((m["rerun"], path))
    for _, path in sorted(candidates, reverse=True):
        try:
            return path, validate_raw(pd.read_csv(path), asof, min_rows=MIN_ROWS.get(universe, 1) if minimum is None else minimum)
        except (ValueError, OSError) as e:
            print(f"[snapshot] ignoring invalid {path}: {e}")
    return None


def atomic_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(name, index=False)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_raw(root: Path, universe: str, asof: str, df: pd.DataFrame, *, minimum: int | None = None) -> Path:
    """Preserve every pre-existing file; never overwrite a valid published snapshot."""
    required = MIN_ROWS.get(universe, 1) if minimum is None else minimum
    current = find_raw(root, universe, asof, minimum=required)
    if current is not None:
        return current[0]
    clean = validate_raw(df, asof, min_rows=required)
    base = root / asof[:7].replace("-", "") / f"icc_live_{universe}_{asof[:4]}_{asof[5:].replace('-', '')}.csv"
    path = base
    revision = 0
    while path.exists():
        revision += 1
        path = base.with_stem(f"{base.stem}_r{revision}")
    atomic_csv(path, clean)
    return path


def file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()
