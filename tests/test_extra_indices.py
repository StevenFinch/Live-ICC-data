from contextlib import redirect_stdout
from datetime import date
from io import StringIO
import unittest

import pandas as pd
import requests
from unittest.mock import patch

from backend import run_extra_indices, icc_market_live


class ExtraIndexStatusTests(unittest.TestCase):
    def test_partial_optional_index_failure_returns_nonzero_for_workflow_visibility(self):
        with patch.object(run_extra_indices, "require_live_session", return_value=date(2026, 12, 15)), patch.object(
            run_extra_indices, "RUN_ORDER", ["sp100", "dow30"]
        ), patch.object(
            run_extra_indices,
            "run_one",
            side_effect=[(True, "saved sp100"), RuntimeError("Wikipedia returned 429")],
        ), redirect_stdout(StringIO()):
            with self.assertRaises(SystemExit) as raised:
                run_extra_indices.main()

        self.assertEqual(raised.exception.code, 1)

    def test_all_optional_indexes_successful_returns_normally(self):
        with patch.object(run_extra_indices, "require_live_session", return_value=date(2026, 12, 15)), patch.object(
            run_extra_indices, "RUN_ORDER", ["sp100", "dow30"]
        ), patch.object(
            run_extra_indices,
            "run_one",
            side_effect=[(True, "saved sp100"), (True, "saved dow30")],
        ), redirect_stdout(StringIO()):
            self.assertIsNone(run_extra_indices.main())


class ExtraIndexConstituentTests(unittest.TestCase):
    def test_rate_limited_dow_uses_independent_list_without_repeating_denied_request(self):
        expected = ["X" + chr(65 + i // 26) + chr(65 + i % 26) for i in range(30)]
        refused, alternate = requests.Response(), requests.Response()
        refused.status_code, alternate.status_code = 429, 200
        alternate._content = pd.DataFrame({"Symbol": expected}).to_html(index=False).encode()
        with patch.object(run_extra_indices.requests, "get", side_effect=[refused, alternate]) as get:
            self.assertEqual(run_extra_indices.fetch_dow30(), expected)
        self.assertEqual([call.args[0] for call in get.call_args_list], [
            run_extra_indices.INDEX_URLS["dow30"], run_extra_indices.ALTERNATE_URLS["dow30"],
        ])

    def test_short_dow_fallback_is_rejected(self):
        partial = pd.DataFrame({"Symbol": ["ABC"] * 30})
        with patch.object(run_extra_indices, "read_html_tables", side_effect=[RuntimeError("429"), [partial]]):
            with self.assertRaisesRegex(RuntimeError, "No plausible constituent table"):
                run_extra_indices.fetch_dow30()

    def test_moved_constituent_pages_are_used_and_parsed(self):
        cases = [
            ("dow30", "List_of_Dow_Jones_Industrial_Average_companies", "Symbol", 30),
            ("ndx100", "List_of_NASDAQ-100_companies", "Ticker", 101),
            ("rut1000", "List_of_Russell_1000_companies", "Symbol", 1000),
        ]
        for universe, page, column, count in cases:
            with self.subTest(universe=universe):
                # Distinct alphabetic symbols through 1,000 rows, matching the
                # current dedicated Wikipedia table layouts.
                expected = [
                    "X" + chr(65 + i // 676) + chr(65 + (i // 26) % 26) + chr(65 + i % 26)
                    for i in range(count)
                ]
                members = pd.DataFrame({"Company": ["Example"] * count, column: expected})
                history = pd.DataFrame({"Year": [2024, 2025], "Return": [1, 2]})
                html = history.to_html(index=False) + members.to_html(index=False)
                with patch.object(run_extra_indices, "get_text", return_value=html) as get:
                    self.assertEqual(run_extra_indices.FETCHERS[universe](), expected)
                    get.assert_called_once_with("https://en.wikipedia.org/wiki/" + page)

    def test_history_only_page_does_not_become_membership_data(self):
        html = pd.DataFrame({"Year": range(1900, 1930), "Return": range(30)}).to_html(index=False)
        with patch.object(run_extra_indices, "get_text", return_value=html):
            with self.assertRaisesRegex(RuntimeError, "No plausible constituent table"):
                run_extra_indices.fetch_dow30()

    def test_partial_membership_still_fails_count_guard(self):
        table = pd.DataFrame({"Company": ["Example"], "Symbol": ["ABC"]})
        with patch.object(run_extra_indices, "read_html_tables", return_value=[table]):
            with self.assertRaisesRegex(RuntimeError, "No plausible constituent table"):
                run_extra_indices.fetch_rut1000()

    def test_direct_cli_membership_lookup_uses_shared_parser(self):
        icc_market_live._index_tickers.cache_clear()
        self.addCleanup(icc_market_live._index_tickers.cache_clear)
        with patch.dict(run_extra_indices.FETCHERS, {"dow30": lambda: ["ABC"]}):
            self.assertEqual(icc_market_live._index_tickers("dow30"), ["ABC"])


if __name__ == "__main__":
    unittest.main()
