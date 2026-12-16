from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import pandas as pd

from backend.market_calendar import EASTERN, require_live_session
from backend.snapshot_store import atomic_csv, find_raw, save_raw, validate_raw
from backend.pipeline_guard import decide
from backend.validate_daily_snapshot import find_derived, publication_ready, validate_derived
from backend import build_docs_data as build
from backend import ensure_daily_derived
from backend.validate_public_site import expected_index_snapshot_pairs, validate_index_history, validate_site

DAY = "2026-12-04"


def frame(n=3, day=DAY):
    return pd.DataFrame({
        "ticker": [f"T{i}" for i in range(n)], "mktcap": range(1, n+1),
        "ICC": [0.02 + i / (n * 8) for i in range(n)],
        "date": day, "sector": "Technology", "bm": [0.01 + i / n for i in range(n)],
    })


class OverviewBuilderTests(unittest.TestCase):
    def test_overview_only_shows_values_for_true_aggregate_series(self):
        market_latest = pd.DataFrame([
            {"date": "2026-12-14", "family": "all_market", "daily_icc": 0.091, "method": "ICC calculation"},
            {"date": "2026-12-14", "family": "sp500", "daily_icc": 0.085, "method": "ICC calculation"},
        ])
        market_monthly = pd.DataFrame([
            {"month_end_date": "2026-12-14", "family": "all_market", "daily_icc": 0.091},
            {"month_end_date": "2026-11-30", "family": "all_market", "daily_icc": 0.087},
            {"month_end_date": "2026-10-30", "family": "all_market", "daily_icc": 0.086},
            {"month_end_date": "2026-12-14", "family": "sp500", "daily_icc": 0.085},
        ])
        value_latest = pd.DataFrame([
            {"date": "2026-12-14", "ivp": 0.043, "method": "ICC calculation"},
        ])
        value_monthly = pd.DataFrame([
            {"month_end_date": "2026-12-14", "ivp": 0.043},
            {"month_end_date": "2026-11-30", "ivp": 0.034},
        ])
        industry_latest = pd.DataFrame([
            {"date": "2026-12-14", "group": "Basic Materials", "daily_icc": 0.09},
            {"date": "2026-12-14", "group": "Energy", "daily_icc": 0.10},
        ])
        indices_latest = pd.DataFrame([
            {"date": "2026-12-14", "family": "dow30", "daily_icc": 0.07},
            {"date": "2026-12-14", "family": "sp500", "daily_icc": 0.08},
        ])
        etf_latest = pd.DataFrame([
            {"date": "2026-12-04", "ticker": "DIA", "icc": 0.07},
            {"date": "2026-12-04", "ticker": "SPY", "icc": 0.08},
        ])
        country_latest = pd.DataFrame([
            {"date": "2026-12-04", "country": "Argentina", "icc": 0.19},
            {"date": "2026-12-04", "country": "Brazil", "icc": 0.13},
        ])
        empty = pd.DataFrame()
        family_data = {
            "marketwide": (market_latest, empty, market_monthly),
            "value": (value_latest, empty, value_monthly),
            "industry": (industry_latest, empty, empty),
            "indices": (indices_latest, empty, empty),
            "etf": (etf_latest, empty, empty),
            "country": (country_latest, empty, empty),
        }

        rows = {row["dataset"]: row for row in build.build_overview_rows(family_data)}

        self.assertAlmostEqual(rows["All market"]["latest_value"], 0.091)
        self.assertEqual(rows["All market"]["month_1_date"], "2026-12-14")
        self.assertAlmostEqual(rows["All market"]["month_2_value"], 0.087)
        self.assertEqual(rows["Value premium ICC"]["metric_label"], "IVP")
        self.assertAlmostEqual(rows["Value premium ICC"]["latest_value"], 0.043)

        for label, count, date in [
            ("Industry ICC", 2, "2026-12-14"),
            ("Index ICC", 2, "2026-12-14"),
            ("ETF ICC", 2, "2026-12-04"),
            ("Country / Region Level ICC", 2, "2026-12-04"),
        ]:
            self.assertIsNone(rows[label]["latest_value"])
            self.assertEqual(rows[label]["series_count"], count)
            self.assertEqual(rows[label]["latest_date"], date)
            self.assertIn("series", rows[label]["metric_label"].lower())


class TrendPayloadTests(unittest.TestCase):
    def test_marketwide_trend_keeps_each_aggregate_series_and_all_dates(self):
        daily = pd.DataFrame([
            {"date": "2026-12-11", "family": "all_market", "daily_icc": 0.08, "method": "ICC calculation"},
            {"date": "2026-12-11", "family": "sp500", "daily_icc": 0.075, "method": "ICC calculation"},
            {"date": "2026-12-14", "family": "all_market", "daily_icc": 0.082, "method": "Historical backcast"},
            {"date": "2026-12-14", "family": "sp500", "daily_icc": 0.077, "method": "Historical backcast"},
        ])
        payload = build.build_trend_payload("marketwide", daily)
        self.assertEqual(payload["series"], ["all_market", "sp500"])
        self.assertEqual(payload["observation_count"], 4)
        self.assertEqual(payload["date_start"], "2026-12-11")
        self.assertEqual(payload["date_end"], "2026-12-14")
        self.assertEqual(payload["rows"][-1][3], "Historical backcast")
        self.assertEqual(payload["rows"][-1][4], "ICC")

    def test_value_trend_keeps_value_growth_and_spread_distinct(self):
        daily = pd.DataFrame([
            {"date": "2026-12-11", "value_icc": 0.12, "growth_icc": 0.09, "ivp": 0.03, "method": "ICC calculation"},
            {"date": "2026-12-14", "value_icc": 0.13, "growth_icc": 0.10, "ivp": 0.03, "method": "Historical backcast"},
        ])
        payload = build.build_trend_payload("value", daily)
        self.assertEqual(payload["series"], ["Growth ICC", "IVP", "Value ICC"])
        self.assertEqual(payload["observation_count"], 6)
        ivp_rows = [row for row in payload["rows"] if row[1] == "IVP"]
        self.assertEqual([row[4] for row in ivp_rows], ["IVP", "IVP"])
        self.assertAlmostEqual(ivp_rows[-1][2], 0.03)

    def test_component_trend_uses_actual_sector_and_omits_missing_values(self):
        daily = pd.DataFrame([
            {"date": "2026-12-11", "group": "Energy", "daily_icc": 0.08, "method": "ICC calculation"},
            {"date": "2026-12-11", "group": "Technology", "daily_icc": None, "method": "Unavailable"},
            {"date": "2026-12-14", "group": "Energy", "daily_icc": 0.09, "method": "Historical backcast"},
            {"date": "2026-12-14", "group": "Technology", "daily_icc": 0.11, "method": "ICC calculation"},
        ])
        payload = build.build_trend_payload("industry", daily)
        self.assertEqual(payload["series"], ["Energy", "Technology"])
        self.assertEqual(payload["observation_count"], 3)
        self.assertEqual([row[1] for row in payload["rows"]], ["Energy", "Energy", "Technology"])


class DerivedLookupTests(unittest.TestCase):
    def write_etf_pair(self, root: Path, tag: str, day: str) -> None:
        folder = root / "derived" / "etf" / "202612"
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "date": [day],
            "ticker": ["SPY"],
            "icc": [0.08],
            "method": ["ICC calculation"],
            "status": ["ok"],
        }).to_csv(folder / f"etf_icc_{tag}.csv", index=False)
        pd.DataFrame({"date": [day], "ticker": ["SPY"]}).to_csv(
            folder / f"etf_constituents_{tag}.csv", index=False
        )

    def test_find_derived_accepts_full_and_legacy_compact_date_tags(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_etf_pair(root, "2026_12_14", "2026-12-14")
            panel, members = find_derived(root, "etf", "2026-12-14")
            self.assertTrue(panel.is_file())
            self.assertTrue(members.is_file())

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_etf_pair(root, "2026_1214", "2026-12-14")
            panel, members = find_derived(root, "etf", "2026-12-14")
            self.assertTrue(panel.is_file())
            self.assertTrue(members.is_file())

    def test_find_derived_never_reuses_a_stale_panel_for_a_new_target_date(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_etf_pair(root, "2026_12_04", "2026-12-04")
            self.assertIsNone(find_derived(root, "etf", "2026-12-14"))


class DailyDerivedRefreshTests(unittest.TestCase):
    def test_derived_refresh_refuses_to_use_a_previous_session_raw_snapshot(self):
        with patch("backend.ensure_daily_derived.find_raw", return_value=None), patch.dict(
            os.environ, {"ICC_ASOF_DATE": "2026-12-14"}
        ), patch("backend.ensure_daily_derived.build_etf_icc_panel") as build_etf:
            with self.assertRaisesRegex(RuntimeError, "No valid US-all snapshot for 2026-12-14"):
                ensure_daily_derived.main()
            build_etf.assert_not_called()


class IndexHistoryValidationTests(unittest.TestCase):
    def make_index_fixture(self, root: Path) -> tuple[Path, dict, dict]:
        (root / "config").mkdir(parents=True)
        (root / "config" / "legacy_snapshot_manifest.json").write_text(json.dumps({
            "cutoff_date": "2026-12-04",
            "snapshots": [{
                "path": "data/202612/icc_live_dow30_2026_1204.csv",
                "date": "2026-12-04",
                "universe": "dow30",
                "n_firms": 30,
            }],
        }))
        docs_data = root / "docs" / "data"
        downloads = docs_data / "downloads"
        downloads.mkdir(parents=True)
        history = downloads / "indices_daily.csv"
        history.write_text("family,date\nDow30,2026-12-04\n")
        catalog = {"families": {"indices": {"daily_history_csv": "./data/downloads/indices_daily.csv"}}}
        manifest = {"raw": [{"universe": "dow30", "date": "2026-12-04"}]}
        return docs_data, catalog, manifest

    def test_index_history_integrity_is_preserved_even_when_latest_optional_series_is_stale(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs_data, catalog, manifest = self.make_index_fixture(root)
            # The archived history can legitimately end before the publication
            # target when an optional live index source was rate-limited.
            validate_index_history(docs_data, catalog, manifest, "2026-12-14", root)

    def test_index_history_validator_rejects_missing_archived_series(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs_data, catalog, manifest = self.make_index_fixture(root)
            (docs_data / "downloads" / "indices_daily.csv").write_text("family,date\n")
            with self.assertRaisesRegex(ValueError, "Published index daily history mismatch"):
                validate_index_history(docs_data, catalog, manifest, "2026-12-14", root)

    def test_index_history_validator_rejects_manifest_omissions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs_data, catalog, manifest = self.make_index_fixture(root)
            manifest["raw"] = []
            with self.assertRaisesRegex(ValueError, "Source manifest index snapshots mismatch"):
                validate_index_history(docs_data, catalog, manifest, "2026-12-14", root)


class StoreTests(unittest.TestCase):
    def test_invalid_rows_and_mixed_dates_rejected(self):
        df = frame()
        df.loc[0, "date"] = "2026-12-03"
        with self.assertRaises(ValueError):
            validate_raw(df, DAY)
        with self.assertRaises(ValueError):
            validate_raw(frame(), DAY, min_rows=4)
        duplicate = pd.concat([frame(), frame()], ignore_index=True)
        with self.assertRaises(ValueError):
            validate_raw(duplicate, DAY)

    def test_existing_snapshot_is_immutable_and_bad_revision_does_not_win(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = save_raw(root, "test", DAY, frame())
            contents = path.read_bytes()
            atomic_csv(path.with_stem(path.stem + "_r1"), frame(day="2026-12-03"))
            self.assertEqual(find_raw(root, "test", DAY)[0], path)
            self.assertEqual(save_raw(root, "test", DAY, frame(10)), path)
            self.assertEqual(path.read_bytes(), contents)
            self.assertIsNone(find_raw(root, "test", "2026-12-07"))

    def test_date_override_cannot_backdate_live_quotes(self):
        with patch.dict(os.environ, {"ICC_ASOF_DATE": DAY}):
            with self.assertRaises(RuntimeError):
                require_live_session(datetime(2026, 12, 7, 18, tzinfo=EASTERN))
        with patch.dict(os.environ, {"ICC_ASOF_DATE": "2026-12-07"}):
            with self.assertRaises(RuntimeError):
                require_live_session(datetime(2026, 12, 7, 10, tzinfo=EASTERN))

    def test_failed_derived_panel_not_eligible(self):
        panel = pd.DataFrame({"date": [DAY], "ticker": ["SPY"], "icc": [None], "method": ["Unavailable"], "status": ["error"]})
        members = pd.DataFrame({"date": [DAY]})
        with self.assertRaises(ValueError):
            validate_derived(panel, members, DAY, "ticker")

    def test_before_close_skips_no_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            mode, _, _ = decide(Path(temp), datetime(2026, 12, 15, 10, 33, tzinfo=EASTERN), manual=True, rebuild_only=False)
            self.assertEqual(mode, "skip")

    def test_after_close_collects(self):
        with tempfile.TemporaryDirectory() as temp:
            mode, date, _ = decide(Path(temp), datetime(2026, 12, 15, 17, 30, tzinfo=EASTERN), manual=False, rebuild_only=False)
            self.assertEqual((mode, date), ("collect", "2026-12-15"))

    def test_push_rebuild_only_uses_latest_core_session_when_derived_is_stale(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            atomic_csv(data / "202612/icc_live_usall_2026_1214.csv", frame(day="2026-12-14"))
            atomic_csv(data / "202612/icc_live_sp500_2026_1214.csv", frame(day="2026-12-14"))
            with patch("backend.pipeline_guard.core_ready", return_value=True), patch(
                "backend.pipeline_guard.publication_ready",
                side_effect=AssertionError("offline rebuild must not require same-day optional derived panels"),
            ):
                mode, day, reason = decide(
                    data,
                    datetime(2026, 12, 15, 10, 33, tzinfo=EASTERN),
                    manual=False,
                    rebuild_only=True,
                )
            self.assertEqual((mode, day), ("rebuild", "2026-12-14"))
            self.assertIn("optional derived panels", reason)

    def test_publication_validator_allows_stale_derived_only_when_explicitly_enabled(self):
        data = Path("unused")
        with patch("backend.validate_daily_snapshot.core_ready", return_value=True), patch(
            "backend.validate_daily_snapshot.find_derived", return_value=None
        ):
            with patch.dict(os.environ, {"ICC_ALLOW_STALE_DERIVED": "true"}):
                self.assertTrue(publication_ready(data, "2026-12-14"))
            with patch.dict(os.environ, {"ICC_ALLOW_STALE_DERIVED": "false"}):
                self.assertFalse(publication_ready(data, "2026-12-14"))
        with patch("backend.validate_daily_snapshot.core_ready", return_value=False):
            with patch.dict(os.environ, {"ICC_ALLOW_STALE_DERIVED": "true"}):
                self.assertFalse(publication_ready(data, "2026-12-14"))

    def test_legacy_filename_disagreement_is_frozen_but_new_mismatch_rejected(self):
        import hashlib
        import json
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            path = data / "202612/icc_live_test_2026_1203.csv"
            atomic_csv(path, frame())
            blob = path.read_bytes()
            digest = hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
            config = root / "config"
            config.mkdir()
            (config / "legacy_snapshot_manifest.json").write_text(json.dumps({"cutoff_date": DAY, "snapshots": [{"path": path.relative_to(root).as_posix(), "date": DAY, "universe": "test", "git_blob_sha": digest, "n_firms": 3}]}))
            with patch.multiple(build, REPO=root, DATA_DIR=data), patch.dict(os.environ, {"ICC_ASOF_DATE": DAY}):
                snapshots = build.discover_snapshots()
                self.assertEqual(len(snapshots), 1)
                self.assertEqual(snapshots[0].date, DAY)
                atomic_csv(path, frame(4))
                with self.assertRaisesRegex(ValueError, "Published historical source changed"):
                    build.discover_snapshots()


    def test_pre_cutoff_backcast_is_included_but_untrusted_snapshot_is_skipped(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            seed_path = data / "202608/icc_live_dow30_2026_0814.csv"
            backcast_path = data / "202608/icc_live_dow30_2026_0817.csv"
            untrusted_path = data / "202608/icc_live_dow30_2026_0818.csv"
            atomic_csv(seed_path, frame(30, "2026-08-14"))

            backcast = frame(30, "2026-08-17")
            backcast["data_status"] = "reconstructed_backcast"
            backcast["reconstruction_type"] = "historical_price_plus_frozen_seed_fundamentals"
            backcast["price_source"] = "yfinance:daily_close"
            backcast["fundamentals_asof"] = "2026-08-14"
            backcast["membership_asof"] = "2026-08-14"
            backcast["seed_age_sessions"] = 1
            backcast["source_snapshot"] = "data/202608/icc_live_dow30_2026_0814.csv"
            backcast["source_icc_method"] = "forecast_icc"
            backcast["reconstruction_note"] = "Historical close plus frozen seed fundamentals."
            atomic_csv(backcast_path, backcast)
            atomic_csv(untrusted_path, frame(30, "2026-08-18"))

            config = root / "config"
            config.mkdir()
            (config / "legacy_snapshot_manifest.json").write_text(
                json.dumps({"cutoff_date": "2026-12-04", "snapshots": []})
            )
            with patch.multiple(build, REPO=root, DATA_DIR=data), patch.dict(
                os.environ, {"ICC_ASOF_DATE": "2026-12-14"}
            ):
                snapshots = build.discover_snapshots()

            self.assertEqual([snapshot.path for snapshot in snapshots], [backcast_path])
            self.assertEqual(snapshots[0].date, "2026-08-17")
            self.assertIn("YFinance", build.snapshot_method(snapshots[0]))



    def test_unpublished_legacy_backcast_without_seed_age_requires_frozen_seed_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            seed_path = data / "202608/icc_live_dow30_2026_0814.csv"
            backcast_path = data / "202608/icc_live_dow30_2026_0817.csv"
            atomic_csv(seed_path, frame(30, "2026-08-14"))

            backcast = frame(30, "2026-08-17")
            backcast["data_status"] = "reconstructed_backcast"
            backcast["reconstruction_type"] = "historical_price_plus_frozen_seed_fundamentals"
            backcast["price_source"] = "yfinance:daily_close"
            backcast["fundamentals_asof"] = "2026-08-14"
            backcast["membership_asof"] = "2026-08-14"
            backcast["source_snapshot"] = "data/202608/icc_live_dow30_2026_0814.csv"
            backcast["source_icc_method"] = "forecast_icc"
            backcast["reconstruction_note"] = "Historical close plus frozen seed fundamentals."
            atomic_csv(backcast_path, backcast)

            config = root / "config"
            config.mkdir()
            manifest_path = config / "legacy_snapshot_manifest.json"
            manifest_path.write_text(json.dumps({"cutoff_date": "2026-12-04", "snapshots": []}))

            with patch.multiple(build, REPO=root, DATA_DIR=data), patch.dict(
                os.environ, {"ICC_ASOF_DATE": "2026-12-14"}
            ):
                with self.assertRaisesRegex(RuntimeError, "Unable to reproduce"):
                    build.discover_snapshots()

                blob = seed_path.read_bytes()
                git_blob_sha = hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
                manifest_path.write_text(json.dumps({
                    "cutoff_date": "2026-12-04",
                    "snapshots": [{
                        "path": "data/202608/icc_live_dow30_2026_0814.csv",
                        "git_blob_sha": git_blob_sha,
                        "date": "2026-08-14",
                        "universe": "dow30",
                        "n_firms": 30,
                    }],
                }))
                snapshots = build.discover_snapshots()

            self.assertIn(backcast_path, [snapshot.path for snapshot in snapshots])

    def test_legacy_published_backcast_without_seed_age_is_verified_by_manifest_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            seed_path = data / "202608/icc_live_dow30_2026_0814.csv"
            backcast_path = data / "202608/icc_live_dow30_2026_0817.csv"
            atomic_csv(seed_path, frame(30, "2026-08-14"))

            backcast = frame(30, "2026-08-17")
            backcast["data_status"] = "reconstructed_backcast"
            backcast["reconstruction_type"] = "historical_price_plus_frozen_seed_fundamentals"
            backcast["price_source"] = "yfinance:daily_close"
            backcast["fundamentals_asof"] = "2026-08-14"
            backcast["membership_asof"] = "2026-08-14"
            backcast["source_snapshot"] = "data/202608/icc_live_dow30_2026_0814.csv"
            backcast["source_icc_method"] = "forecast_icc"
            backcast["reconstruction_note"] = "Legacy published backcast with immutable manifest hash."
            atomic_csv(backcast_path, backcast)
            digest = hashlib.sha256(backcast_path.read_bytes()).hexdigest()

            config = root / "config"
            config.mkdir()
            (config / "legacy_snapshot_manifest.json").write_text(
                json.dumps({"cutoff_date": "2026-12-04", "snapshots": []})
            )
            docs_data = root / "docs" / "data"
            docs_data.mkdir(parents=True)
            (docs_data / "source_manifest.json").write_text(json.dumps({
                "raw": [{
                    "source_file": "data/202608/icc_live_dow30_2026_0817.csv",
                    "universe": "dow30",
                    "date": "2026-08-17",
                    "data_status": "reconstructed_backcast",
                    "fundamentals_asof": "2026-08-14",
                    "membership_asof": "2026-08-14",
                    "seed_age_sessions": None,
                    "sha256": digest,
                }],
            }))

            with patch.multiple(build, REPO=root, DATA_DIR=data), patch.dict(
                os.environ, {"ICC_ASOF_DATE": "2026-12-14"}
            ):
                snapshots = build.discover_snapshots()

            self.assertEqual([snapshot.path for snapshot in snapshots], [backcast_path])

    def test_expected_index_pairs_use_frozen_dates_and_only_audited_pre_cutoff_backcasts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            frozen_path = data / "202612/icc_live_dow30_2026_1203.csv"
            backcast_path = data / "202608/icc_live_ndx100_2026_0817.csv"
            untrusted_path = data / "202608/icc_live_rut1000_2026_0818.csv"
            new_path = data / "202612/icc_live_sp500_2026_1207.csv"
            non_index_path = data / "202608/icc_live_usall_2026_0817.csv"
            for path in (frozen_path, backcast_path, untrusted_path, new_path, non_index_path):
                path.parent.mkdir(parents=True, exist_ok=True)

            frozen_path.write_text("ticker,date\nAAA,2026-12-04\n")
            backcast_path.write_text(
                "ticker,data_status\nAAA,reconstructed_backcast\nBBB,reconstructed_backcast\n"
            )
            untrusted_path.write_text("ticker,ICC\nAAA,0.08\n")
            new_path.write_text("ticker,data_status\nAAA,\n")
            non_index_path.write_text("ticker,data_status\nAAA,reconstructed_backcast\n")
            config = root / "config"
            config.mkdir()
            (config / "legacy_snapshot_manifest.json").write_text(json.dumps({
                "cutoff_date": "2026-12-04",
                "snapshots": [{
                    "path": "data/202612/icc_live_dow30_2026_1203.csv",
                    "date": "2026-12-04",
                    "universe": "dow30",
                    "n_firms": 1,
                }],
            }))

            expected = expected_index_snapshot_pairs(root, "2026-12-14")
            self.assertEqual(expected, {
                ("dow30", "2026-12-04"),
                ("ndx100", "2026-08-17"),
                ("sp500", "2026-12-07"),
            })

    def test_mixed_backcast_status_is_rejected_by_publication_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data/202608"
            data.mkdir(parents=True)
            (data / "icc_live_ndx100_2026_0817.csv").write_text(
                "ticker,data_status\nAAA,reconstructed_backcast\nBBB,\n"
            )
            config = root / "config"
            config.mkdir()
            (config / "legacy_snapshot_manifest.json").write_text(
                json.dumps({"cutoff_date": "2026-12-04", "snapshots": []})
            )
            with self.assertRaisesRegex(ValueError, "Mixed data_status"):
                expected_index_snapshot_pairs(root, "2026-12-14")



    def test_raw_archive_tree_keeps_monthly_zip_and_removes_annual_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs = root / "docs"
            downloads = docs / "data" / "downloads" / "raw_snapshots"
            first = root / "data" / "202612" / "icc_live_usall_2026_1214.csv"
            second = root / "data" / "202612" / "icc_live_usall_2026_1211.csv"
            first.parent.mkdir(parents=True)
            first.write_text("ticker,ICC,date\nAAA,0.05,2026-12-14\n")
            second.write_text("ticker,ICC,date\nBBB,0.06,2026-12-11\n")

            annual = downloads / "usall" / "raw_usall_2026_all.zip"
            annual.parent.mkdir(parents=True)
            annual.write_bytes(b"obsolete annual bundle")
            annual_stamp = annual.with_suffix(".zip.inputs.sha256")
            annual_stamp.write_text("obsolete\n")

            records = [
                {
                    "raw_group": "usall", "year": "2026", "month": "12",
                    "date": "2026-12-14", "universe": "usall",
                    "source_file": "data/202612/icc_live_usall_2026_1214.csv",
                },
                {
                    "raw_group": "usall", "year": "2026", "month": "12",
                    "date": "2026-12-11", "universe": "usall",
                    "source_file": "data/202612/icc_live_usall_2026_1211.csv",
                },
            ]

            with patch.multiple(build, REPO=root, DOCS_DIR=docs, RAW_DOWNLOADS=downloads):
                tree = build.build_raw_tree(records)

            year = tree["usall"]["years"][0]
            month = year["months"][0]
            self.assertIsNone(year["download_all_zip"])
            self.assertIsNotNone(month["download_all_zip"])
            self.assertFalse(annual.exists())
            self.assertFalse(annual_stamp.exists())

            monthly = downloads / "usall" / "2026" / "raw_usall_2026_12_all.zip"
            with zipfile.ZipFile(monthly) as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {first.name, second.name},
                )

class OfflinePublicationTests(unittest.TestCase):
    def test_real_archived_session_offline_build_and_reproducibility(self):
        """Use the known source date (last healthy snapshot when incident was audited)."""
        root = Path(__file__).resolve().parents[1]
        from backend.validate_daily_snapshot import publication_ready
        if not publication_ready(root / "data", DAY):
            self.skipTest("known historical fixtures not available in this checkout")
        with tempfile.TemporaryDirectory() as temp:
            # Copy only two exact archived raw panels plus the two archived derived pairs.
            import shutil
            from backend.snapshot_store import file_sha256
            work = Path(temp)
            data = work / "data"
            docs = work / "docs"
            files = [find_raw(root / "data", u, DAY)[0] for u in ("usall", "sp500")]
            for kind in ("etf", "country_adr"):
                files.extend(find_derived(root / "data", kind, DAY))
            for p in files:
                dest = work / p.relative_to(root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest)
            config = work / "config"
            config.mkdir(parents=True, exist_ok=True)
            (config / "legacy_snapshot_manifest.json").write_text(json.dumps({"snapshots": []}))
            before = {p.relative_to(work): file_sha256(p) for p in data.rglob("*.csv")}
            commit = "a" * 40
            with patch.multiple(build, REPO=work, DATA_DIR=data, DOCS_DIR=docs, DOCS_DATA=docs / "data", DOWNLOADS=docs / "data/downloads", RAW_DOWNLOADS=docs / "data/downloads/raw_snapshots", FAMILY_DOWNLOADS=docs / "data/downloads/families"), patch.dict(os.environ, {"ICC_ASOF_DATE": DAY, "ICC_SOURCE_COMMIT": commit}), patch("sys.argv", ["build_docs_data"]):
                self.assertEqual(decide(data, datetime(2026, 12, 15, 10, 33, tzinfo=EASTERN), manual=True, rebuild_only=False)[:2], ("rebuild", DAY))
                build.main()
                validate_site(docs, DAY, commit)
                first = {p.relative_to(docs): file_sha256(p) for p in docs.rglob("*") if p.is_file()}
                build.main()
                second = {p.relative_to(docs): file_sha256(p) for p in docs.rglob("*") if p.is_file()}
                self.assertEqual(first, second)
            self.assertEqual(before, {p.relative_to(work): file_sha256(p) for p in data.rglob("*.csv")})
            self.assertFalse(list((docs / "data/downloads/raw_snapshots").rglob("*.csv")))
