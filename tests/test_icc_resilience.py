"""Offline reproductions for transient quota failures and interrupted publication."""
from contextlib import redirect_stdout
from datetime import date, datetime
from io import StringIO
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

import run_daily_icc as daily
from backend import build_docs_data as build
from backend import country_adr_sources as countries
from backend import ensure_daily_derived as derived
from backend import holdings_sources as holdings
from backend import icc_market_live as live
from backend import pipeline_guard as guard
from backend import repair_yfinance_history as history
from backend.market_calendar import EASTERN
from backend.snapshot_store import file_sha256, find_raw, save_raw


DAY = "2026-12-24"
SESSION = date.fromisoformat(DAY)
MEMBERS = [f"T{i}" for i in range(503)]


def sample(names):
    return pd.DataFrame({"date": DAY, "ticker": names, "mktcap": 100., "ICC": 0.08})


class CoreTests(unittest.TestCase):
    def test_quota_retry_keeps_successes_skips_ineligible_and_deduplicates(self):
        def fetch(ticker):
            seen.append(ticker)
            if ticker == "BAD" or (ticker == "GOOG" and seen.count("GOOG") == 1):
                reason = "rate_limit" if ticker == "GOOG" else "missing_positive_eps"
                return None, {"ticker": ticker, "unavailable_reason": reason}
            return {"ticker": ticker, "mktcap": 10., "ICC": .08}, {"ticker": ticker}

        seen = []
        with patch.object(live, "_fetch", side_effect=fetch), patch.object(live.time, "sleep"), patch.object(
            live, "_today_et", return_value=SESSION
        ):
            panel, diag = live.get_live_panel_with_diagnostics(["A", "GOOG", "BAD", "A"], retry_transient=True)
        self.assertEqual(seen, ["A", "GOOG", "BAD", "GOOG"])
        self.assertEqual(panel.ticker.tolist(), ["A", "GOOG"])
        self.assertEqual(len(diag), 3)
        self.assertEqual(diag.set_index("ticker").loc["GOOG", "first_failure"], "rate_limit")

    def test_persistent_rate_limit_does_not_burn_through_universe(self):
        with patch.object(live, "_fetch", side_effect=lambda t: (None, {"ticker": t, "unavailable_reason": "rate_limit"})) as fetch, patch.object(
            live.time, "sleep"
        ):
            panel, _ = live.get_live_panel_with_diagnostics(MEMBERS, retry_transient=True)
        self.assertTrue(panel.empty)
        self.assertLessEqual(fetch.call_count, 80)

    def test_december_24_quota_bursts_do_not_truncate_sweep(self):
        # The archived diagnostics contain repeated 29-symbol quota bursts.
        names = MEMBERS[:150]
        seen = set()
        def fetch(ticker):
            is_burst = int(ticker[1:]) % 50 < 29
            if is_burst and ticker not in seen:
                seen.add(ticker)
                return None, {"ticker": ticker, "unavailable_reason": "rate_limit"}
            return {"ticker": ticker, "ICC": .08, "mktcap": 100.}, {"ticker": ticker}
        with patch.object(live, "_fetch", side_effect=fetch), patch.object(live.time, "sleep"), patch.object(
            live, "_today_et", return_value=SESSION
        ):
            panel, diag = live.get_live_panel_with_diagnostics(names, retry_transient=True)
        self.assertEqual(len(diag), len(names))
        self.assertEqual(set(panel.ticker), set(names))
        self.assertEqual(diag.attempts.eq(2).sum(), 87)

    def test_stale_quote_is_never_stamped_as_today(self):
        with patch.object(live.yf, "Ticker") as ticker, patch.dict(os.environ, {"ICC_ASOF_DATE": DAY}):
            ticker.return_value.info = {
                "regularMarketPrice": 50, "marketCap": 500, "forwardEps": 5,
                "regularMarketTime": datetime(2026, 12, 23, 16, tzinfo=EASTERN).timestamp(),
            }
            row, diag = live._fetch("ABC")
        self.assertIsNone(row)
        self.assertEqual(diag["unavailable_reason"], "wrong_quote_date")

    def test_partial_primary_membership_uses_validated_alternate(self):
        live._index_tickers.cache_clear()
        self.addCleanup(live._index_tickers.cache_clear)
        with patch.object(live, "_fetch_index_tickers", return_value=["XYZ"]), patch(
            "backend.run_extra_indices.fetch_constituents", return_value=MEMBERS
        ) as fallback:
            self.assertEqual(live._index_tickers("sp500"), MEMBERS)
            fallback.assert_called_once_with("sp500", 490, 520)

    def test_membership_cannot_leak_across_sessions(self):
        with TemporaryDirectory() as tmp, patch.object(daily, "_index_tickers", return_value=MEMBERS) as get:
            data = Path(tmp)
            self.assertEqual(daily.membership(data, DAY, live=True), sorted(MEMBERS))
            self.assertEqual(daily.membership(data, DAY, live=False), sorted(MEMBERS))
            self.assertEqual(daily.membership(data, "2026-12-23", live=False), [])
            get.assert_called_once()

    def test_377_matches_plus_26_new_rows_clear_the_original_403_floor(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            raw = sample(MEMBERS[:377] + [f"EXT{i}" for i in range(700)])
            save_raw(data, "usall", DAY, raw)
            with patch.object(daily, "get_live_panel_with_diagnostics", return_value=(
                sample(MEMBERS[377:403]), pd.DataFrame()
            )) as supplement, patch.object(daily, "_write_coverage"):
                panel = daily.same_session_index_subset(data, DAY, MEMBERS, supplement=True)
            self.assertEqual(set(supplement.call_args.args[0]), set(MEMBERS[377:]))
            self.assertEqual(set(panel.ticker), set(MEMBERS[:403]))

    def test_backcast_cannot_become_an_original_index(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            raw = sample(MEMBERS + [f"EXT{i}" for i in range(600)])
            raw["data_status"] = "reconstructed_backcast"
            save_raw(data, "usall", DAY, raw)
            with patch.object(daily, "get_live_panel_with_diagnostics") as fetch:
                self.assertIsNone(daily.same_session_index_subset(data, DAY, MEMBERS, supplement=True))
                fetch.assert_not_called()

    def test_incomplete_sweep_saves_complete_index_but_not_truncated_market(self):
        names = MEMBERS + [f"EXT{i}" for i in range(1500)]
        with TemporaryDirectory() as tmp, patch.dict(os.environ), patch.object(
            daily, "DATA", Path(tmp)
        ), patch.object(daily, "require_live_session", return_value=SESSION), patch.object(
            daily, "get_us_tickers", return_value=names
        ), patch.object(daily, "_index_tickers", return_value=MEMBERS), patch.object(
            daily, "get_live_panel_with_diagnostics", return_value=(sample(names[:1200]), sample(names[:1200]))
        ) as fetch, patch.object(daily, "_write_coverage"):
            with self.assertRaisesRegex(RuntimeError, "Incomplete US-all"):
                daily.main()
            self.assertEqual(set(fetch.call_args.args[0][:503]), set(MEMBERS))
            self.assertIsNone(find_raw(Path(tmp), "usall", DAY))
            self.assertEqual(len(find_raw(Path(tmp), "sp500", DAY)[1]), 503)


class RecoveryTests(unittest.TestCase):
    def test_partial_history_retries_only_missing_dates_preserving_first_close(self):
        first = {"A": {"2026-12-23": 1.}, "B": {DAY: 3.}}
        retry = {"A": {"2026-12-23": 999., DAY: 2.}}
        with patch.object(history, "_download_one_batch", side_effect=[first, retry]) as download, patch.object(
            history.time, "sleep"
        ):
            prices = history.download_close_prices(["A", "B"], date(2026, 12, 23), SESSION,
                                                   needed={"A": {DAY, "2026-12-23"}, "B": {DAY}})
        self.assertEqual(download.call_args.args[0], ["A"])
        self.assertEqual(prices["A"], {"2026-12-23": 1., DAY: 2.})

    def test_empty_close_provider_is_bounded(self):
        with patch.object(history.yf, "download", return_value=pd.DataFrame()) as download, patch.object(
            history.time, "sleep"
        ):
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(history.download_close_prices(MEMBERS, SESSION, SESSION), {})
            self.assertIn("::warning::No price data", output.getvalue())
        self.assertEqual(download.call_count, 9)

    def test_archived_sp500_outage_reproduces_and_retries_without_writes_to_raw(self):
        # Only replay the saved Close field. The estimator must reproduce the
        # archived ICCs independently from the prior session's fundamentals.
        repo = Path(__file__).resolve().parents[1]
        day = "2026-12-22"
        original = find_raw(repo / "data", "sp500", "2026-12-21")
        expected = find_raw(repo / "data", "sp500", day)
        if original is None or expected is None:
            self.skipTest("December 21-22 archive fixtures unavailable")
        prices = {r.ticker: {day: r.price} for r in expected[1].itertuples()}
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"GITHUB_OUTPUT": ""}), patch.multiple(
            history, REPO=Path(tmp), DATA_DIR=Path(tmp) / "data"
        ), patch.object(history, "download_close_prices", return_value=prices) as download, patch.object(
            history, "latest_completed_session_date", return_value=SESSION
        ), redirect_stdout(StringIO()):
            seed = Path(tmp) / original[0].relative_to(repo)
            seed.parent.mkdir(parents=True)
            shutil.copyfile(original[0], seed)
            options = dict(end_date=date.fromisoformat(day), universes=["sp500"], max_seed_age_sessions=10,
                           min_coverage=.8, batch_size=100)
            history.run(**options)
            path, actual = find_raw(history.DATA_DIR, "sp500", day)
            self.assertTrue(actual.data_status.eq("reconstructed_backcast").all())
            self.assertTrue(actual.fundamentals_asof.eq("2026-12-21").all())
            pd.testing.assert_series_equal(actual.set_index("ticker").ICC, expected[1].set_index("ticker").ICC,
                                           check_exact=False, atol=1e-12, rtol=0)
            digest = file_sha256(path)
            history.run(**options)
            self.assertEqual(file_sha256(path), digest)
            self.assertEqual(file_sha256(seed), file_sha256(original[0]))
            download.assert_called_once()

    def test_noop_dry_run_does_not_write_manifest(self):
        with TemporaryDirectory() as tmp, patch.object(history, "DATA_DIR", Path(tmp)), patch.object(
            history, "latest_completed_session_date", return_value=SESSION
        ), patch.object(history, "trading_sessions", return_value=[SESSION]), patch.dict(os.environ, {"GITHUB_OUTPUT": ""}):
            history.run(end_date=SESSION, universes=["usall"], max_seed_age_sessions=10,
                        min_coverage=.8, batch_size=100, dry_run=True)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_retry_retains_earlier_manifest_entries(self):
        with TemporaryDirectory() as tmp, patch.object(history, "DATA_DIR", Path(tmp)):
            for name in ["usall", "sp500", "usall"]:
                path = history.write_manifest(SESSION, {"saved": [{"path": name, "sha256": name}]})
            self.assertEqual([r["path"] for r in json.loads(path.read_text())["saved"]], ["usall", "sp500"])

    def test_morning_detects_partial_publication_on_holiday(self):
        now = datetime(2026, 12, 25, 8, tzinfo=EASTERN)
        with TemporaryDirectory() as tmp, patch.object(guard, "core_ready", return_value=True):
            data = Path(tmp) / "data"
            manifest = Path(tmp) / "docs/data/source_manifest.json"
            manifest.parent.mkdir(parents=True)
            for day, mode in [("2026-12-23", "rebuild"), (DAY, "skip")]:
                manifest.write_text(json.dumps({"asof_date": day}))
                result = guard.decide(data, now, manual=False, rebuild_only=False, recover_missing=True)
                self.assertEqual(result[:2], (mode, DAY))


class DerivedTests(unittest.TestCase):
    def test_incomplete_target_panel_cannot_displace_last_valid_pair(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"ICC_ASOF_DATE": DAY}):
            root = Path(tmp)
            folder = root / "data/derived/etf/202612"
            folder.mkdir(parents=True)
            previous = "2026-12-23"
            for day in (previous, DAY):
                pd.DataFrame([{"date": day, "ticker": "SPY", "icc": 0.09, "method": "ICC calculation",
                               "status": "icc_calculation"}]).to_csv(
                    folder / f"etf_icc_{day.replace('-', '_')}.csv", index=False)
            pd.DataFrame([{"date": previous, "etf": "SPY", "symbol": "ABC"}]).to_csv(
                folder / "etf_constituents_2026_12_23.csv", index=False)
            with patch.multiple(build, REPO=root, DATA_DIR=root / "data"):
                latest, _, _ = build.read_derived_family("etf")
            self.assertEqual(latest.date.tolist(), [previous])

    def test_percentages_are_consistent_and_partial_weights_stay_partial(self):
        table = pd.DataFrame({"Symbol": ["ABC", "DEF"], "% Assets": ["2.00%", "0.75%"]})
        weights = holdings.parse_holdings_table(table).weight
        self.assertEqual(weights.tolist(), [.02, .0075])
        self.assertAlmostEqual(weights.sum(), .0275)

    def test_spdr_point_weights_and_top_holdings_index(self):
        spdr = pd.DataFrame({"Ticker": ["ABC", "DEF"], "Weight": [2., .75]})
        self.assertEqual(holdings.parse_holdings_table(spdr).weight.tolist(), [.02, .0075])
        top = pd.DataFrame({"Symbol": ["ABC", "DEF"], "Holding Percent": [.02, .0075]}).set_index("Symbol")
        self.assertEqual(holdings.parse_holdings_table(top).weight.tolist(), [.02, .0075])
        self.assertTrue(holdings.parse_holdings_table(spdr.rename(columns={"Weight": "Price"})).empty)

    def test_country_reuses_archived_same_day_rows_during_outage(self):
        base = sample(["ABC", "DEF"])
        base["country"] = "Canada"
        candidates = pd.DataFrame({"ticker": ["ABC", "DEF"], "country_hint": "Canada"})
        with patch.object(countries, "build_candidate_universe", return_value=candidates), patch.object(
            countries.yf, "Ticker"
        ) as lookup, patch.object(countries, "get_live_panel_for_tickers") as collect:
            panel, members = countries.build_country_region_icc_panel(DAY, base_usall=base)
            lookup.assert_not_called()
            collect.assert_not_called()
        self.assertAlmostEqual(panel.iloc[0].icc, .08)
        self.assertEqual(len(members), 2)

    def test_etf_failure_does_not_cancel_country(self):
        with patch.dict(os.environ, {"ICC_ASOF_DATE": DAY}), patch.object(
            derived, "find_raw", return_value=(None, sample(["A"]))
        ), patch.object(derived, "find_derived", return_value=None), patch.object(
            derived, "require_live_session"
        ), patch.object(derived, "_archive", side_effect=[RuntimeError("ETF down"), None]) as archive:
            with self.assertRaisesRegex(RuntimeError, "ETF down"):
                derived.main()
            self.assertEqual([c.args[0] for c in archive.call_args_list], ["etf", "country_adr"])
