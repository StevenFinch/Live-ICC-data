from __future__ import annotations

import io
import os
import pathlib
import re
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Callable

import pandas as pd
import requests

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from backend.icc_market_live import get_live_panel
from backend.market_calendar import require_live_session, get_asof_date
from backend.snapshot_store import find_raw, save_raw

BAD_SYM = re.compile(r"[^A-Z\.\-]")
USER_AGENT = "Live-ICC-data/1.0 (https://github.com/StevenFinch/Live-ICC-data)"
# Wikipedia moved these constituent lists off the main index articles.
# Use the dedicated current-membership pages, not the history articles.
INDEX_URLS = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "sp100": "https://en.wikipedia.org/wiki/S%26P_100",
    "dow30": "https://en.wikipedia.org/wiki/List_of_Dow_Jones_Industrial_Average_companies",
    "ndx100": "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies",
    "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
    "rut1000": "https://en.wikipedia.org/wiki/List_of_Russell_1000_companies",
}
RUN_ORDER = ["sp100", "dow30", "ndx100", "sp400", "sp600", "rut1000"]
ALTERNATE_URLS = {
    "dow30": "https://www.slickcharts.com/dowjones",
    "ndx100": "https://www.slickcharts.com/nasdaq100",
    "sp500": "https://www.slickcharts.com/sp500",
}


def today_et() -> datetime:
    """Return current New York datetime."""
    return datetime.now(ZoneInfo("America/New_York"))


def month_dir() -> pathlib.Path:
    """Return current month output directory."""
    now = get_asof_date()
    out = REPO / "data" / f"{now.year}{now.month:02d}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def date_tag() -> str:
    """Return date tag used by raw ICC filenames."""
    now = get_asof_date()
    return f"{now.year}_{now.month:02d}{now.day:02d}"


def existing_nonempty_file(universe: str) -> pathlib.Path | None:
    """Return existing non-empty output file for today's index universe."""
    result = find_raw(REPO / "data", universe, get_asof_date().isoformat())
    return result[0] if result else None


def get_text(url: str, timeout: int = 30, retries: int = 3) -> str:
    """Fetch HTML with retries."""
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            r.raise_for_status()
            return r.text
        except requests.RequestException as exc:
            last_error = exc
            if exc.response is not None and 400 <= exc.response.status_code < 500:
                # Allow the independent source to take over on refusal or quota.
                break
            if attempt < retries:
                time.sleep(0.8 * attempt)
    raise RuntimeError(f"Failed to fetch {url}: {last_error}")


def read_html_tables(url: str) -> list[pd.DataFrame]:
    """Read all HTML tables from a URL."""
    tables = pd.read_html(io.StringIO(get_text(url)))
    if not tables:
        raise RuntimeError(f"No HTML tables found at {url}")
    return tables


def normalize_symbols(series: pd.Series) -> list[str]:
    """Normalize symbols into Yahoo-compatible tickers."""
    out = series.astype(str).str.strip().str.replace(r"\s+", "", regex=True).str.replace(".", "-", regex=False).str.upper().tolist()
    return [s for s in out if s and not BAD_SYM.search(s)]


def find_table_by_columns(tables: list[pd.DataFrame], required_cols: list[str], min_rows: int) -> pd.DataFrame:
    """Find the first table with all required columns and enough rows."""
    for df in tables:
        cols = [str(c).strip() for c in df.columns]
        lower_cols = {c.lower(): c for c in cols}
        if all(col.lower() in lower_cols for col in required_cols) and len(df) >= min_rows:
            out = df.copy()
            out.columns = cols
            return out
    raise RuntimeError(f"Could not find table with columns {required_cols}")


def constituents_from_url(url: str, minimum: int, maximum: int) -> list[str]:
    """Find an actual constituent table using symbol aliases and plausible counts."""
    candidates = []
    for table in read_html_tables(url):
        for col in table.columns:
            label = " ".join(str(x) for x in col) if isinstance(col, tuple) else str(col)
            label = re.sub(r"\[.*?\]", "", label).strip().lower()
            if label not in {"symbol", "ticker", "ticker symbol", "stock symbol"}:
                continue
            tickers = list(dict.fromkeys(normalize_symbols(table[col].dropna())))
            if minimum <= len(tickers) <= maximum:
                candidates.append(tickers)
    if not candidates:
        raise RuntimeError(f"No plausible constituent table at {url}")
    return max(candidates, key=len)


def fetch_constituents(universe: str, minimum: int, maximum: int) -> list[str]:
    url = INDEX_URLS[universe]
    try:
        selected = constituents_from_url(url, minimum, maximum)
    except (OSError, RuntimeError, ValueError, IndexError) as exc:
        if universe not in ALTERNATE_URLS:
            raise
        print(f"[run_extra_indices] {universe} primary list unavailable ({exc}), checking alternate")
        url = ALTERNATE_URLS[universe]
        selected = constituents_from_url(url, minimum, maximum)
    print(f"[run_extra_indices] {universe}: {len(selected)} constituents from {url}")
    return selected


def fetch_sp100(): return fetch_constituents("sp100", 90, 110)
def fetch_dow30(): return fetch_constituents("dow30", 30, 30)
def fetch_ndx100(): return fetch_constituents("ndx100", 90, 115)
def fetch_sp400(): return fetch_constituents("sp400", 350, 450)
def fetch_sp600(): return fetch_constituents("sp600", 500, 650)
def fetch_rut1000(): return fetch_constituents("rut1000", 800, 1100)


FETCHERS: dict[str, Callable[[], list[str]]] = {
    "sp100": fetch_sp100,
    "dow30": fetch_dow30,
    "ndx100": fetch_ndx100,
    "sp400": fetch_sp400,
    "sp600": fetch_sp600,
    "rut1000": fetch_rut1000,
}


def run_one(universe: str) -> tuple[bool, str]:
    """Fetch constituents, compute ICC panel, and save the result."""
    existing = existing_nonempty_file(universe)
    if existing is not None:
        return True, f"skip existing {existing.name}"
    tickers = FETCHERS[universe]()
    deduped = list(dict.fromkeys(tickers))
    asof = get_asof_date().isoformat()
    base = find_raw(REPO / "data", "usall", asof)
    if base is None:
        raise RuntimeError(f"US-all input missing for {asof}")
    if "data_status" in base[1] and base[1]["data_status"].fillna("").ne("").any():
        raise RuntimeError("Cannot mix reconstructed US-all rows with current index constituents")
    panel = base[1][base[1]["ticker"].isin(deduped)].copy()
    missing = sorted(set(deduped) - set(panel["ticker"]))
    if missing:
        extra = get_live_panel(missing)
        if extra is not None and not extra.empty:
            panel = pd.concat([panel, extra], ignore_index=True)
    if len(panel) < max(5, int(len(deduped) * 0.4)):
        raise RuntimeError(f"Too few valid ICC firms for {universe}: {len(panel)}/{len(deduped)}")
    out = save_raw(REPO / "data", universe, asof, panel)
    return True, f"saved {out.name} with {len(panel)} rows"


def main() -> None:
    """Run all extra index jobs."""
    os.environ["ICC_ASOF_DATE"] = require_live_session().isoformat()
    ok, bad = [], []
    for universe in RUN_ORDER:
        try:
            success, msg = run_one(universe)
            print(f"[run_extra_indices] {universe}: {msg}")
            ok.append(universe) if success else bad.append(universe)
        except Exception as exc:
            print(f"[run_extra_indices] FAILED on {universe}: {type(exc).__name__}: {exc}")
            bad.append(universe)
    print(f"[run_extra_indices] success={ok}")
    print(f"[run_extra_indices] failed={bad}")
    if bad:
        print(f"::warning::Unavailable optional indices for this session: {', '.join(bad)}. Earlier observations retain their original dates.")
        # Return a failing step outcome so the workflow can publish the core
        # session while explicitly relaxing only the optional-index freshness
        # requirement. The workflow marks this step continue-on-error.
        raise SystemExit(1)


if __name__ == "__main__":
    main()

