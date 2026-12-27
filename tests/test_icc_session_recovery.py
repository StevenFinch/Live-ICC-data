"""Exercise the paths triggered when only part of a session is available."""
from contextlib import redirect_stdout
from datetime import date
from io import StringIO
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from backend import icc_market_live as live
from backend import pipeline_guard as guard
from backend import reconcile_recent as recent
from backend import recover_sp500_from_usall as recovery
from backend import repair_yfinance_history as history
from backend.snapshot_store import file_sha256, find_raw, save_raw


class CollectorContinuityTests(unittest.TestCase):
    def test_unvisited_symbols_go_before_permanent_failures(self):
        # Yahoo sometimes leaves a stretch of invalid listings with no price.
        # A second pass must reach the tickers behind that stretch.
        missing = [f"EMPTY{i}" for i in range(100)]
        symbols = missing + ["AAPL", "MSFT"]
        def fetch(symbol):
            if symbol in missing:
                return None, {"ticker": symbol, "unavailable_reason": "missing_price"}
            return {"ticker": symbol, "ICC": .07, "mktcap": 99.}, {"ticker": symbol}
        with patch.object(live, "_fetch", side_effect=fetch), patch.object(live.time, "sleep"), patch.object(
            live, "_today_et", return_value=date(2026, 12, 24)
        ):
            panel, diag = live.get_live_panel_with_diagnostics(symbols, retry_transient=True)
        self.assertEqual(len(diag), len(symbols))
        self.assertEqual(panel.ticker.tolist(), ["AAPL", "MSFT"])
        self.assertEqual(diag[diag.ticker == "AAPL"].attempts.item(), 1)

    def test_retry_prioritizes_temporary_failures(self):
        seen = []
        def fetch(symbol):
            seen.append(symbol)
            if symbol == "LIMIT" and seen.count(symbol) == 2:
                return {"ticker": symbol, "ICC": .07, "mktcap": 100.}, {"ticker": symbol}
            reason = "rate_limit" if symbol == "LIMIT" else "missing_price"
            return None, {"ticker": symbol, "unavailable_reason": reason}
        with patch.object(live, "_fetch", side_effect=fetch), patch.object(live.time, "sleep"), patch.object(
            live, "_today_et", return_value=date(2026, 12, 24)
        ):
            live.get_live_panel_with_diagnostics(["EMPTY", "LIMIT"], retry_transient=True)
        self.assertEqual(seen, ["EMPTY", "LIMIT", "LIMIT", "EMPTY"])

    def test_deadline_also_bounds_backoff(self):
        with patch.object(live, "_fetch", return_value=(None, {"ticker": "A", "unavailable_reason": "rate_limit"})), patch.object(
            live.time, "monotonic", return_value=90.
        ), patch.object(live.time, "sleep") as wait:
            live.get_live_panel_with_diagnostics(["A"], retry_transient=True, deadline=91.)
        self.assertLessEqual(sum(c.args[0] for c in wait.call_args_list), 1.)

    def test_no_undated_price_in_session_snapshot(self):
        with patch.dict(os.environ, {"ICC_ASOF_DATE": "2026-12-24"}), patch.object(live.yf, "Ticker") as t:
            t.return_value.info = {"regularMarketPrice": 100., "marketCap": 200., "forwardEps": 5.}
            t.return_value.get_eps_trend.return_value = {}
            row, diag = live._fetch("ABC")
        self.assertIsNone(row)
        self.assertEqual(diag["unavailable_reason"], "missing_quote_time")


class HistoricalContinuityTests(unittest.TestCase):
    def test_bad_seed_row_does_not_poison_eligible_estimates(self):
        source = dict(price=60., FE1=5., g2=.06, shares=10., dividend=1., mktcap=600., icc_method="forecast_icc")
        rows = [dict(source, ticker=name) for name in ["VALID", "ZERO", "NONE", "INF", "BADBOOK"]]
        rows[1]["g2"] = 0
        rows[2]["icc_method"] = None
        rows[3]["FE1"] = float("inf")
        rows[4].update(bvps="N/A", g2=None)
        prices = {r["ticker"]: {"2026-12-22": 57.} for r in rows}
        panel = history.build_reconstructed_snapshot(
            pd.DataFrame(rows), prices, date(2026, 12, 22), seed_date="2026-12-21", seed_path="seed.csv"
        )
        self.assertEqual(panel.ticker.tolist(), ["VALID", "BADBOOK"])
        self.assertTrue(pd.isna(panel.bm.iloc[1]))
        self.assertTrue(panel.g2_defaulted.iloc[1])
        self.assertEqual(panel.g2.iloc[1], .04)

    def test_existing_smaller_original_is_preserved_even_below_reconstruction_threshold(self):
        with TemporaryDirectory() as tmp, patch.multiple(
            history, REPO=Path(tmp), DATA_DIR=Path(tmp) / "data"
        ), patch.object(history, "latest_completed_session_date", return_value=date(2026, 12, 24)), patch.object(
            history, "download_close_prices"
        ) as download:
            seed = pd.DataFrame(dict(ticker=[f"T{i}" for i in range(500)], date="2026-12-21", ICC=.08,
                                     shares=10., mktcap=500., price=50., FE1=5., g2=.04, dividend=0., icc_method="forecast_icc"))
            save_raw(history.DATA_DIR, "sp500", "2026-12-21", seed)
            small = seed.iloc[:300][["ticker", "date", "ICC", "mktcap"]].assign(date="2026-12-22")
            path = save_raw(history.DATA_DIR, "sp500", "2026-12-22", small)
            result = history.run(end_date=date(2026, 12, 22), universes=["sp500"], max_seed_age_sessions=10,
                                 min_coverage=.80, batch_size=100, target_only=True)
            self.assertFalse(result["saved"])
            self.assertEqual(find_raw(history.DATA_DIR, "sp500", "2026-12-22")[0], path)
            download.assert_not_called()

    def test_replay_hidden_gap_behind_later_original_and_interrupted_publication(self):
        fixtures = Path(__file__).resolve().parents[1] / "data"
        before, hole, later = "2026-12-21", "2026-12-22", "2026-12-24"
        expected = find_raw(fixtures, "sp500", hole)
        original = find_raw(fixtures, "sp500", before)
        newest = find_raw(fixtures, "sp500", later)
        if not all([expected, original, newest]):
            self.skipTest("December session archive unavailable")
        prices = {r.ticker: {hole: r.price} for r in expected[1].itertuples()}
        target = date.fromisoformat(later)
        with TemporaryDirectory() as tmp, patch.multiple(
            history, REPO=Path(tmp), DATA_DIR=Path(tmp) / "data"
        ), patch.object(recovery, "DATA", history.DATA_DIR), patch.object(
            history, "latest_completed_session_date", return_value=target
        ), patch.object(recovery, "latest_completed_session_date", return_value=target), patch.object(
            history, "download_close_prices", return_value=prices
        ) as download, redirect_stdout(StringIO()):
            repo, data = history.REPO, history.DATA_DIR
            (repo / "config").mkdir()
            (repo / "config/legacy_snapshot_manifest.json").write_text(json.dumps({"cutoff_date": "2026-12-20"}))
            manifest = repo / "docs/data/source_manifest.json"
            manifest.parent.mkdir(parents=True)
            data_month = data / "202612"
            data_month.mkdir(parents=True)
            for src, _ in [original, newest]:
                shutil.copyfile(src, data_month / src.name)
            raw = []
            for day in (before, hole, "2026-12-23", later):
                for universe in recent.CORE:
                    if (universe, day) == ("sp500", hole):
                        continue
                    if find_raw(data, universe, day) is None:
                        panel = pd.DataFrame(dict(ticker=[f"T{i}" for i in range(1100)], date=day, mktcap=10., ICC=.07))
                        save_raw(data, universe, day, panel)
                    raw.append({"date": day, "universe": universe})
            manifest.write_text(json.dumps({"asof_date": later, "raw": raw}))
            self.assertTrue(recent.reconcile(target))
            path, actual = find_raw(data, "sp500", hole)
            self.assertTrue(actual.fundamentals_asof.eq(before).all())
            self.assertTrue(actual.data_status.eq("reconstructed_backcast").all())
            pd.testing.assert_series_equal(actual.set_index("ticker").ICC, expected[1].set_index("ticker").ICC,
                                           check_exact=False, atol=1e-12, rtol=0)
            digest = file_sha256(path)
            self.assertTrue(recent.reconcile(target))  # checkpoint saved, website still behind
            raw.append({"date": hole, "universe": "sp500"})
            manifest.write_text(json.dumps({"asof_date": later, "raw": raw}))
            self.assertFalse(recent.reconcile(target))
            download.assert_called_once()
            self.assertEqual(download.call_args.args[1:3], (date.fromisoformat(hole),) * 2)
            self.assertEqual(file_sha256(path), digest)
            for src, _ in [original, newest]:
                self.assertEqual(file_sha256(data_month / src.name), file_sha256(src))

    def test_year_boundary_has_only_actual_sessions_and_no_legacy_repairs(self):
        with TemporaryDirectory() as tmp, patch.multiple(
            history, REPO=Path(tmp), DATA_DIR=Path(tmp) / "data"
        ), patch.object(recovery, "recover", return_value="unavailable"), patch.object(
            history, "run", return_value={"saved": [], "skipped": []}
        ) as repair:
            (history.REPO / "config").mkdir()
            (history.REPO / "config/legacy_snapshot_manifest.json").write_text('{"cutoff_date":"2026-12-30"}')
            manifest = history.REPO / "docs/data/source_manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text('{"asof_date":"2027-01-04","raw":[]}')
            self.assertFalse(recent.reconcile(date(2027, 1, 4)))
            repair.assert_called_once_with(end_date=date(2026, 12, 31), universes=["usall", "sp500"],
                                           max_seed_age_sessions=10, min_coverage=.80, batch_size=100, target_only=True)

    def test_interior_repair_only_runs_on_idle_schedule_and_keeps_latest_session(self):
        with TemporaryDirectory() as temp, patch.object(recent, "reconcile", return_value=True) as repair:
            output = Path(temp) / "output"
            for event, mode, offline, expected in [
                ("push", "rebuild", "true", "rebuild"),
                ("workflow_dispatch", "skip", "true", "skip"),
                ("schedule", "collect", "false", "collect"),
                ("schedule", "repair", "false", "repair"),
                ("schedule", "skip", "false", "rebuild"),
            ]:
                output.write_text("")
                with patch.dict(os.environ, GITHUB_OUTPUT=str(output), GITHUB_EVENT_NAME=event, REBUILD_ONLY=offline), patch.object(
                    guard, "decide", return_value=(mode, "2026-12-24", "fixture")
                ), redirect_stdout(StringIO()):
                    guard.main()
                self.assertIn(f"mode={expected}\n", output.read_text())
                self.assertIn("target_date=2026-12-24\n", output.read_text())
            repair.assert_called_once_with(date(2026, 12, 24))

    def test_outage_stops_duplicate_historical_batches(self):
        gaps = {date(2026, 12, d): ["usall"] for d in (23, 22)}
        result = {"saved": [], "skipped": [{"universe": "usall", "recovered_rows": 0, "reason": "outage"}]}
        with patch.object(recent, "inspect_recent", return_value=(False, gaps)), patch.object(
            history, "run", return_value=result
        ) as repair, redirect_stdout(StringIO()):
            self.assertFalse(recent.reconcile(date(2026, 12, 24)))
            repair.assert_called_once()
