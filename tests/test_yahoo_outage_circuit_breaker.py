"""Regression tests for repeated unusable Yahoo fundamentals responses."""
import unittest
from datetime import date
from unittest.mock import patch
from backend import icc_market_live

class OutageCircuitBreakerTests(unittest.TestCase):
    def test_stops_after_100_consecutive_failures(self):
        symbols = [f"T{i}" for i in range(250)]
        def missing(sym):
            return None, {"ticker": sym, "fetch_status": "failed", "unavailable_reason": "missing_price"}
        with patch.object(icc_market_live, "_fetch", side_effect=missing) as mocked, patch.object(icc_market_live, "PAUSE_SEC", 0):
            panel, diag = icc_market_live.get_live_panel_with_diagnostics(symbols)
        self.assertTrue(panel.empty)
        self.assertEqual(len(diag), 100)
        self.assertEqual(mocked.call_count, 100)

    def test_success_resets_failure_streak(self):
        symbols = [f"T{i}" for i in range(201)]
        def intermittent(sym):
            if int(sym[1:]) % 75 == 0:
                return {"ticker": sym, "ICC": 0.08, "mktcap": 100., "shares": 1., "bvps": 5.}, {"ticker": sym, "fetch_status": "ok", "mktcap": 100.}
            return None, {"ticker": sym, "fetch_status": "failed", "mktcap": None}
        with patch.object(icc_market_live, "_fetch", side_effect=intermittent), patch.object(icc_market_live, "PAUSE_SEC", 0), patch.object(icc_market_live, "_today_et", return_value=date(2026, 12, 21)):
            panel, diag = icc_market_live.get_live_panel_with_diagnostics(symbols)
        self.assertEqual(len(diag), len(symbols))
        self.assertEqual(len(panel), 3)

if __name__ == "__main__":
    unittest.main()
