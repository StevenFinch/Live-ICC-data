"""Exercise the paths triggered when only part of a session is available."""
from datetime import date
import os
import unittest
from unittest.mock import patch

from backend import icc_market_live as live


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
