"""Regression tests for the scheduled live and historical-recovery paths."""
from datetime import datetime
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from backend import icc_market_live
from backend.market_calendar import EASTERN
from backend.pipeline_guard import decide


class DailyRecoveryTests(unittest.TestCase):
    def test_coverage_summary_uses_logical_path_outside_checkout(self):
        with TemporaryDirectory() as repo, TemporaryDirectory() as runner:
            coverage = Path(runner) / "icc-coverage"
            panel = pd.DataFrame({"ticker": ["A"], "mktcap": [100], "icc_method": ["forecast_icc"]})
            diagnostics = pd.DataFrame({"ticker": ["A"], "mktcap": [100]})
            with patch.multiple(icc_market_live, ROOT=Path(repo), COVERAGE_DIR=coverage), patch.dict(os.environ, {"ICC_ASOF_DATE": "2026-12-15"}):
                icc_market_live._write_coverage("usall", ["A"], panel, diagnostics)
            summary = json.loads((coverage / "usall_coverage_summary_2026_1215.json").read_text())
            self.assertEqual(summary["diagnostics_csv"], "data/coverage/usall_diagnostics_2026_1215.csv")
            self.assertTrue((coverage / Path(summary["diagnostics_csv"]).name).is_file())
            self.assertEqual(summary["n_icc_eligible"], 1)

    def test_morning_recovery_targets_prior_close(self):
        with TemporaryDirectory() as temp, patch("backend.pipeline_guard.core_ready", return_value=False):
            self.assertEqual(decide(Path(temp), datetime(2026, 12, 16, 7, 15, tzinfo=EASTERN), manual=False, rebuild_only=False, recover_missing=True)[:2], ("repair", "2026-12-15"))

    def test_saturday_recovery_targets_friday_not_weekend(self):
        with TemporaryDirectory() as temp, patch("backend.pipeline_guard.core_ready", return_value=False):
            self.assertEqual(decide(Path(temp), datetime(2026, 12, 19, 7, 15, tzinfo=EASTERN), manual=False, rebuild_only=False, recover_missing=True)[:2], ("repair", "2026-12-18"))

    def test_already_complete_prior_core_skips_morning_recovery(self):
        with TemporaryDirectory() as temp, patch("backend.pipeline_guard.core_ready", return_value=True):
            self.assertEqual(decide(Path(temp), datetime(2026, 12, 16, 7, 15, tzinfo=EASTERN), manual=False, rebuild_only=False, recover_missing=True)[:2], ("skip", "2026-12-15"))

    def test_normal_after_close_collection_takes_priority(self):
        with TemporaryDirectory() as temp:
            self.assertEqual(decide(Path(temp), datetime(2026, 12, 16, 17, 30, tzinfo=EASTERN), manual=False, rebuild_only=False, recover_missing=True)[:2], ("collect", "2026-12-16"))

    def test_push_recovery_is_historical_only(self):
        with TemporaryDirectory() as temp, patch("backend.pipeline_guard.core_ready", return_value=False):
            self.assertEqual(decide(Path(temp), datetime(2026, 12, 16, 1, 15, tzinfo=EASTERN), manual=False, rebuild_only=True, recover_missing=True)[:2], ("repair", "2026-12-15"))
            self.assertEqual(decide(Path(temp), datetime(2026, 12, 16, 17, 30, tzinfo=EASTERN), manual=False, rebuild_only=True, recover_missing=True)[0], "skip")

    def test_manual_rebuild_keeps_latest_core_even_when_optional_panels_lag(self):
        with TemporaryDirectory() as temp, patch("backend.pipeline_guard.core_ready", return_value=True):
            data = Path(temp)
            month = data / "202612"
            month.mkdir()
            (month / "icc_live_usall_2026_1215.csv").touch()
            self.assertEqual(decide(data, datetime(2026, 12, 16, 7, 15, tzinfo=EASTERN), manual=True, rebuild_only=False, recover_missing=True)[:2], ("rebuild", "2026-12-15"))

    def test_explicit_offline_rebuild_cannot_trigger_backcast(self):
        with TemporaryDirectory() as temp, patch("backend.pipeline_guard.core_ready", return_value=False):
            self.assertEqual(decide(Path(temp), datetime(2026, 12, 16, 7, 15, tzinfo=EASTERN), manual=True, rebuild_only=True, recover_missing=False)[0], "skip")


if __name__ == "__main__":
    unittest.main()
