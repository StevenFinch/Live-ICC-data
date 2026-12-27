"""Backfill short, recent ICC data gaps with Yahoo Finance daily closes.

The repair deliberately freezes the latest valid seed-date fundamentals and
only replaces the historical market price with Yahoo Finance's daily Close.
These rows are explicitly labelled as backcasts, not point-in-time analyst
consensus estimates. Existing valid snapshots are immutable and never replaced.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf

from backend.icc_market_live import _solve_icc
from backend.market_calendar import latest_completed_session_date
from backend.snapshot_store import (
    MIN_ROWS,
    atomic_csv,
    file_sha256,
    find_raw,
    raw_meta,
    save_raw,
    validate_raw,
)

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data"
DEFAULT_UNIVERSES = (
    "usall", "sp500", "sp100", "sp400", "sp600",
    "dow30", "ndx100", "rut1000",
)
BACKCAST_METHOD = "yfinance_close_frozen_fundamentals_backcast"
BACKCAST_NOTE = (
    "Yahoo Finance historical daily Close combined with frozen seed-date FE1, "
    "growth, dividend, shares, book value and universe membership. Seed age is "
    "recorded in NYSE sessions. This is not point-in-time analyst consensus or "
    "point-in-time index membership."
)


def normalize_ticker(value: Any) -> str:
    return str(value).strip().upper().replace(".", "-")


def trading_sessions(start: date, end: date) -> list[date]:
    """Return official NYSE sessions in the inclusive date interval."""
    if start > end:
        return []
    schedule = mcal.get_calendar("NYSE").schedule(
        start_date=start.isoformat(),
        end_date=end.isoformat(),
    )
    return [pd.Timestamp(value).date() for value in schedule.index]


def required_rows(universe: str, seed_rows: int, min_coverage: float) -> int:
    """Require both the universe floor and a minimum share of seed coverage."""
    floor = MIN_ROWS.get(universe, 1)
    return max(floor, math.ceil(seed_rows * min_coverage))


def find_seed_snapshot(universe: str, end_date: date) -> tuple[Path, str, pd.DataFrame] | None:
    """Find the newest valid ORIGINAL snapshot; never seed from a prior backcast."""
    candidates = []
    for path in DATA_DIR.glob(f"*/icc_live_{universe}_*.csv"):
        meta = raw_meta(path)
        if not meta or meta["universe"] != universe or meta["date"] > end_date.isoformat():
            continue
        candidates.append((meta["date"], meta["rerun"], path))

    minimum = MIN_ROWS.get(universe, 1)
    for snapshot_date, _revision, path in sorted(candidates, reverse=True):
        try:
            frame = pd.read_csv(path)
            if "data_status" in frame.columns:
                if frame["data_status"].fillna("").astype(str).ne("").any():
                    continue
            clean = validate_raw(frame, snapshot_date, min_rows=minimum)
            required = {"price", "dividend", "shares", "FE1", "g2", "icc_method"}
            missing = required - set(clean.columns)
            if missing:
                print(f"[seed] skip {path}: missing columns {sorted(missing)}")
                continue
            return path, snapshot_date, clean
        except Exception as exc:
            print(f"[seed] skip invalid {path}: {type(exc).__name__}: {exc}")
    return None


def _column_name(value: Any) -> str:
    return str(value).strip().casefold()


def extract_close_prices(frame: pd.DataFrame, tickers: list[str]) -> dict[str, dict[str, float]]:
    """Extract Close series from either yfinance MultiIndex column orientation."""
    if frame is None or frame.empty:
        return {}

    requested = {normalize_ticker(t) for t in tickers}
    close: pd.DataFrame | pd.Series | None = None

    if isinstance(frame.columns, pd.MultiIndex):
        for level in range(frame.columns.nlevels):
            matching = [
                value for value in frame.columns.get_level_values(level).unique()
                if _column_name(value) == "close"
            ]
            if matching:
                close = frame.xs(matching[0], axis=1, level=level, drop_level=True)
                break
    elif "Close" in frame.columns and len(tickers) == 1:
        close = frame["Close"].to_frame(name=tickers[0])

    if isinstance(close, pd.Series):
        if len(tickers) != 1:
            return {}
        close = close.to_frame(name=tickers[0])
    if close is None or close.empty:
        return {}

    if isinstance(close.columns, pd.MultiIndex):
        close.columns = [
            normalize_ticker(" ".join(str(part) for part in col if str(part)))
            for col in close.columns
        ]

    result: dict[str, dict[str, float]] = {}
    for column in close.columns:
        ticker = normalize_ticker(column)
        if ticker not in requested:
            continue
        series = pd.to_numeric(close[column], errors="coerce")
        ticker_prices: dict[str, float] = {}
        for stamp, value in series.items():
            if pd.isna(value) or not np.isfinite(value) or float(value) <= 0:
                continue
            parsed = pd.to_datetime(stamp, errors="coerce")
            if pd.isna(parsed):
                continue
            ticker_prices[pd.Timestamp(parsed).date().isoformat()] = float(value)
        if ticker_prices:
            result[ticker] = ticker_prices
    return result


def _download_one_batch(
    tickers: list[str],
    start: date,
    end: date,
    *,
    timeout: int = 45,
    retries: int = 2,
) -> dict[str, dict[str, float]]:
    """Download one ticker batch with a bounded number of provider calls."""
    for attempt in range(retries + 1):
        try:
            frame = yf.download(
                tickers=tickers,
                start=start.isoformat(),
                end=(end + timedelta(days=1)).isoformat(),
                interval="1d",
                auto_adjust=False,
                actions=False,
                group_by="ticker",
                threads=8,
                progress=False,
                timeout=timeout,
            )
            prices = extract_close_prices(frame, tickers)
            if prices:
                return prices
        except Exception as exc:
            print(
                f"[yfinance] batch attempt {attempt + 1} failed "
                f"({len(tickers)} tickers): {type(exc).__name__}: {exc}"
            )
        if attempt < retries:
            time.sleep(1.5 * (attempt + 1))

    # The caller will retry only the missing prices in small batches. Do
    # not recursively expand an outage into thousands of individual calls.
    return {}


def download_close_prices(
    tickers: list[str],
    start: date,
    end: date,
    *,
    batch_size: int = 100,
    needed: dict[str, set[str]] | None = None,
) -> dict[str, dict[str, float]]:
    """Download daily Yahoo Close prices in bounded batches."""
    unique = sorted({normalize_ticker(t) for t in tickers if normalize_ticker(t)})
    all_prices: dict[str, dict[str, float]] = {}
    total_batches = math.ceil(len(unique) / batch_size) if unique else 0
    empty_batches = 0
    for index in range(0, len(unique), batch_size):
        batch = unique[index:index + batch_size]
        batch_number = index // batch_size + 1
        print(
            f"[yfinance] downloading batch {batch_number}/{total_batches} "
            f"({len(batch)} tickers; {start} to {end})"
        )
        batch_prices = _download_one_batch(batch, start, end)
        all_prices.update(batch_prices)
        empty_batches = 0 if batch_prices else empty_batches + 1
        if empty_batches == 3:
            print("::warning::No price data in three consecutive batches. Stopping provider requests.")
            return all_prices
        print(
            f"[yfinance] batch {batch_number}/{total_batches} recovered "
            f"{len(batch_prices)}/{len(batch)} tickers"
        )
        time.sleep(0.25)

    # A ticker can have some dates and still be missing the target close.
    # Preserve earlier successes even if the retry returns a shorter series.
    missing = [
        ticker for ticker in unique if ticker not in all_prices or
        (needed and needed.get(ticker, set()).difference(all_prices[ticker]))
    ]
    if missing:
        print(f"[yfinance] retrying {len(missing)} incomplete histories")
        empty_batches = 0
        for index in range(0, len(missing), 10):
            retry_batch = missing[index:index + 10]
            retry = _download_one_batch(retry_batch, start, end, retries=1)
            for ticker, dates in retry.items():
                history = all_prices.setdefault(ticker, {})
                for day, close in dates.items():
                    history.setdefault(day, close)
            empty_batches = 0 if retry else empty_batches + 1
            if empty_batches == 3:
                print("::warning::No further closes returned by Yahoo during retry")
                break
            time.sleep(0.25)

    print(f"[yfinance] close histories recovered for {len(all_prices)}/{len(unique)} tickers")
    return all_prices


def build_reconstructed_snapshot(
    seed: pd.DataFrame,
    prices: dict[str, dict[str, float]],
    asof: date,
    *,
    seed_date: str,
    seed_path: str,
) -> pd.DataFrame:
    """Recompute ICC from historical close and frozen seed-date fundamentals."""
    rows = []
    date_key = asof.isoformat()
    seed_age_sessions = len(
        trading_sessions(date.fromisoformat(seed_date) + timedelta(days=1), asof)
    )

    for _, source in seed.iterrows():
        ticker = normalize_ticker(source.get("ticker"))
        method = source.get("icc_method")
        if pd.isna(method) or not str(method).strip() or method == BACKCAST_METHOD:
            continue
        price = prices.get(ticker, {}).get(date_key)
        if price is None or not np.isfinite(price) or price <= 0:
            continue

        shares = pd.to_numeric(pd.Series([source.get("shares")]), errors="coerce").iloc[0]
        if not np.isfinite(shares) or shares <= 0:
            seed_price = pd.to_numeric(pd.Series([source.get("price")]), errors="coerce").iloc[0]
            seed_mktcap = pd.to_numeric(pd.Series([source.get("mktcap")]), errors="coerce").iloc[0]
            if not np.isfinite([seed_price, seed_mktcap]).all() or min(seed_price, seed_mktcap) <= 0:
                continue
            shares = float(seed_mktcap) / float(seed_price)
        market_cap = float(price) * float(shares)
        if not np.isfinite(market_cap) or market_cap <= 0:
            continue

        fe1 = pd.to_numeric(pd.Series([source.get("FE1")]), errors="coerce").iloc[0]
        if not np.isfinite(fe1) or fe1 <= 0:
            continue
        growth = pd.to_numeric(pd.Series([source.get("g2")]), errors="coerce").iloc[0]
        growth_defaulted = pd.isna(growth)
        if growth_defaulted:
            growth = 0.04
        dividend = pd.to_numeric(pd.Series([source.get("dividend")]), errors="coerce").iloc[0]
        if pd.isna(dividend) or dividend < 0:
            dividend = 0.0
        book = pd.to_numeric(pd.Series([source.get("bvps")]), errors="coerce").iloc[0]

        icc = _solve_icc(float(price), float(fe1), float(growth), float(dividend))
        if icc is None or not np.isfinite(icc):
            continue

        row = source.to_dict()
        row.update({
            "ticker": ticker,
            "price": float(price),
            "dividend": float(dividend),
            "shares": float(shares),
            "mktcap": market_cap,
            "g2": float(growth),
            "ICC": float(icc),
            "bm": float(book) / float(price) if np.isfinite(book) else np.nan,
            "date": date_key,
            "source_icc_method": str(method).strip(),
            "icc_method": BACKCAST_METHOD,
            "data_status": "reconstructed_backcast",
            "reconstruction_type": "historical_price_plus_frozen_seed_fundamentals",
            "price_source": "yfinance:daily_close",
            "fundamentals_asof": seed_date,
            "membership_asof": seed_date,
            "seed_age_sessions": seed_age_sessions,
            "source_snapshot": seed_path,
            "g2_defaulted": bool(growth_defaulted),
            "reconstruction_note": BACKCAST_NOTE,
        })
        rows.append(row)

    return pd.DataFrame(rows)


def write_manifest(end_date: date, payload: dict[str, Any]) -> Path:
    out_dir = DATA_DIR / "reconstruction"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"yfinance_backfill_{end_date.isoformat()}.json"
    if path.exists():
        # A second attempt may have recovered a different universe.
        previous = json.loads(path.read_text(encoding="utf-8"))
        records = {row["path"]: row for row in previous.get("saved", []) if row.get("path")}
        records.update({row["path"]: row for row in payload["saved"]})
        payload = dict(payload, saved=list(records.values()))
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(path)
    return path


def run(
    *,
    end_date: date,
    universes: list[str],
    max_seed_age_sessions: int,
    min_coverage: float,
    batch_size: int,
    dry_run: bool = False,
    target_only: bool = False,
) -> dict[str, Any]:
    latest_closed = latest_completed_session_date()
    if end_date > latest_closed:
        raise ValueError(
            f"Requested end date {end_date} is not a completed NYSE session; "
            f"latest completed session is {latest_closed}"
        )
    if end_date not in trading_sessions(end_date, end_date):
        raise ValueError(f"Requested end date {end_date} is not an NYSE trading session")

    jobs = []
    skipped = []

    for universe in universes:
        seed_result = find_seed_snapshot(universe, end_date)
        if seed_result is None:
            skipped.append({"universe": universe, "reason": "no valid original seed snapshot"})
            continue

        seed_path, seed_date_text, seed_df = seed_result
        seed_date = date.fromisoformat(seed_date_text)
        sessions = trading_sessions(seed_date + timedelta(days=1), end_date)
        if not sessions:
            skipped.append({"universe": universe, "reason": "already current", "seed_date": seed_date_text})
            continue
        if len(sessions) > max_seed_age_sessions:
            skipped.append({
                "universe": universe,
                "reason": "seed fundamentals/membership exceed the configured age limit",
                "seed_date": seed_date_text,
                "session_age": len(sessions),
                "max_seed_age_sessions": max_seed_age_sessions,
            })
            continue

        minimum = required_rows(universe, len(seed_df), min_coverage)
        missing = [
            session for session in sessions
            if (not target_only or session == end_date)
            and find_raw(DATA_DIR, universe, session.isoformat()) is None
        ]
        if not missing:
            skipped.append({"universe": universe, "reason": "all target snapshots already valid", "seed_date": seed_date_text})
            continue

        jobs.append({
            "universe": universe,
            "seed_path": seed_path,
            "seed_path_relative": seed_path.relative_to(REPO).as_posix(),
            "seed_date": seed_date_text,
            "seed": seed_df,
            "sessions": missing,
            "minimum_rows": minimum,
        })

    if not jobs and target_only:
        return {"saved": [], "skipped": skipped}
    if not jobs:
        # Idempotent retry path: the prior attempt may have committed raw files
        # before failing later in the site-build stage. Preserve and re-index
        # those backcasts so the manifest and GITHUB_OUTPUT remain complete.
        existing_backcasts = []
        requested = set(universes)
        seed_row_counts: dict[str, int | None] = {}
        for path in DATA_DIR.glob("*/*.csv"):
            meta = raw_meta(path)
            if not meta or meta["universe"] not in requested or meta["date"] > end_date.isoformat():
                continue
            try:
                frame = pd.read_csv(path)
                if "data_status" not in frame.columns:
                    continue
                status = frame["data_status"].fillna("").astype(str)
                if frame.empty or not status.eq("reconstructed_backcast").all():
                    continue
                seed_date = str(frame["fundamentals_asof"].dropna().iloc[0]) if "fundamentals_asof" in frame.columns and frame["fundamentals_asof"].notna().any() else ""
                seed_path = str(frame["source_snapshot"].dropna().iloc[0]) if "source_snapshot" in frame.columns and frame["source_snapshot"].notna().any() else ""
                if seed_path not in seed_row_counts:
                    seed_file = REPO / seed_path if seed_path else None
                    try:
                        if seed_file and seed_file.is_file():
                            seed_frame = pd.read_csv(seed_file)
                            seed_row_counts[seed_path] = len(validate_raw(seed_frame, seed_date))
                        else:
                            seed_row_counts[seed_path] = None
                    except Exception:
                        seed_row_counts[seed_path] = None
                seed_rows = seed_row_counts[seed_path]
                try:
                    seed_age_sessions = len(
                        trading_sessions(
                            date.fromisoformat(seed_date) + timedelta(days=1),
                            date.fromisoformat(meta["date"]),
                        )
                    ) if seed_date else None
                except ValueError:
                    seed_age_sessions = None
                coverage = round(len(frame) / seed_rows, 4) if seed_rows else None
                existing_backcasts.append({
                    "universe": meta["universe"],
                    "date": meta["date"],
                    "path": path.relative_to(REPO).as_posix(),
                    "rows": len(frame),
                    "seed_rows": seed_rows,
                    "coverage": coverage,
                    "seed_date": seed_date,
                    "seed_snapshot": seed_path,
                    "seed_age_sessions": seed_age_sessions,
                    "sha256": file_sha256(path),
                    "price_source": "yfinance:daily_close",
                    "fundamentals_policy": "frozen_seed_snapshot",
                })
            except Exception as exc:
                print(f"[backfill] could not index existing backcast {path}: {exc}")

        payload = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "end_date": end_date.isoformat(),
            "source": "Yahoo Finance via yfinance",
            "price_field": "Close",
            "method": BACKCAST_METHOD,
            "limitations": [
                "Only missing sessions after the most recent valid original snapshot are reconstructed.",
                "FE1, g2, dividend, shares, book value and universe membership are frozen at seed_date.",
                "Long-gap backcasts may use stale fundamentals and index membership; inspect seed_age_sessions.",
                "The result is a historical-price backcast, not point-in-time historical analyst consensus.",
                "Existing valid snapshots and the frozen legacy archive through 2026-12-04 are never overwritten.",
                "Seeds older than max_seed_age_sessions are skipped rather than silently carried forward.",
            ],
            "max_seed_age_sessions": max_seed_age_sessions,
            "minimum_seed_coverage": min_coverage,
            "saved": existing_backcasts,
            "skipped": skipped,
            "note": "No new gaps required reconstruction; existing backcasts were re-indexed.",
        }
        if not dry_run:
            manifest_path = write_manifest(end_date, payload)
            payload["manifest_path"] = manifest_path.relative_to(REPO).as_posix()
        github_output = os.environ.get("GITHUB_OUTPUT")
        if github_output:
            with open(github_output, "a", encoding="utf-8") as output:
                output.write(f"end_date={end_date.isoformat()}\n")
                output.write(f"saved_count={len(existing_backcasts)}\n")
        print(json.dumps(payload, indent=2))
        return payload

    needed: dict[str, set[str]] = {}
    for job in jobs:
        days = {day.isoformat() for day in job["sessions"]}
        for ticker in job["seed"]["ticker"]:
            needed.setdefault(normalize_ticker(ticker), set()).update(days)
    all_tickers = sorted(needed)
    earliest = min(job["sessions"][0] for job in jobs)
    prices = download_close_prices(
        all_tickers,
        earliest,
        end_date,
        batch_size=batch_size,
        needed=needed,
    )

    saved = []
    for job in jobs:
        universe = job["universe"]
        seed = job["seed"]
        seed_rows = len(seed)
        minimum = job["minimum_rows"]

        for session in job["sessions"]:
            date_key = session.isoformat()
            # The seed coverage test applies to new estimates. It must not
            # displace a smaller but valid observation from that session.
            if find_raw(DATA_DIR, universe, date_key) is not None:
                continue

            reconstructed = build_reconstructed_snapshot(
                seed,
                prices,
                session,
                seed_date=job["seed_date"],
                seed_path=job["seed_path_relative"],
            )
            coverage = len(reconstructed) / seed_rows if seed_rows else 0.0
            if len(reconstructed) < minimum or coverage < min_coverage:
                skipped.append({
                    "universe": universe,
                    "date": date_key,
                    "reason": "insufficient yfinance close coverage",
                    "seed_rows": seed_rows,
                    "recovered_rows": len(reconstructed),
                    "coverage": round(coverage, 4),
                    "minimum_rows": minimum,
                })
                continue

            if dry_run:
                saved.append({
                    "universe": universe,
                    "date": date_key,
                    "rows": len(reconstructed),
                    "coverage": round(coverage, 4),
                    "seed_age_sessions": int(reconstructed["seed_age_sessions"].max()),
                    "dry_run": True,
                })
                continue

            path = save_raw(
                DATA_DIR,
                universe,
                date_key,
                reconstructed,
                minimum=minimum,
            )
            saved.append({
                "universe": universe,
                "date": date_key,
                "path": path.relative_to(REPO).as_posix(),
                "rows": len(reconstructed),
                "coverage": round(coverage, 4),
                "seed_date": job["seed_date"],
                "seed_snapshot": job["seed_path_relative"],
                "seed_age_sessions": int(reconstructed["seed_age_sessions"].max()),
                "sha256": file_sha256(path),
                "price_source": "yfinance:daily_close",
                "fundamentals_policy": "frozen_seed_snapshot",
            })
            print(
                f"[backfill] saved {path.relative_to(REPO)}: "
                f"{len(reconstructed)}/{seed_rows} rows ({coverage:.1%})"
            )

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "end_date": end_date.isoformat(),
        "source": "Yahoo Finance via yfinance",
        "price_field": "Close",
        "method": BACKCAST_METHOD,
        "limitations": [
            "Only missing sessions after the most recent valid original snapshot are reconstructed.",
            "FE1, g2, dividend, shares, book value and universe membership are frozen at seed_date.",
            "The result is a historical-price backcast, not point-in-time historical analyst consensus.",
            "Existing valid snapshots and the frozen legacy archive through 2026-12-04 are never overwritten.",
            "Seeds older than max_seed_age_sessions are skipped rather than silently carried forward.",
        ],
        "max_seed_age_sessions": max_seed_age_sessions,
        "minimum_seed_coverage": min_coverage,
        "saved": saved,
        "skipped": skipped,
    }
    if not dry_run and (saved or not target_only):
        manifest_path = write_manifest(end_date, payload)
        payload["manifest_path"] = manifest_path.relative_to(REPO).as_posix()

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output and not target_only:
        with open(github_output, "a", encoding="utf-8") as output:
            output.write(f"end_date={end_date.isoformat()}\n")
            output.write(f"saved_count={len(saved)}\n")

    print(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end-date", default="", help="Latest completed NYSE session (default: auto)")
    parser.add_argument("--universes", default=",".join(DEFAULT_UNIVERSES))
    parser.add_argument("--max-seed-age-sessions", type=int, default=10)
    parser.add_argument("--min-coverage", type=float, default=0.80)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    end_date = date.fromisoformat(args.end_date) if args.end_date else latest_completed_session_date()
    universes = [item.strip().lower() for item in args.universes.split(",") if item.strip()]
    unknown = sorted(set(universes) - set(DEFAULT_UNIVERSES))
    if unknown:
        raise ValueError(f"Unknown universes: {unknown}")
    if args.max_seed_age_sessions < 1:
        raise ValueError("--max-seed-age-sessions must be at least 1")
    if not 0 < args.min_coverage <= 1:
        raise ValueError("--min-coverage must be in (0, 1]")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")

    run(
        end_date=end_date,
        universes=universes,
        max_seed_age_sessions=args.max_seed_age_sessions,
        min_coverage=args.min_coverage,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
