import unittest
from datetime import date
from types import SimpleNamespace

import pandas as pd

from backend.build_docs_data import snapshot_method
from backend.repair_yfinance_history import (
    BACKCAST_METHOD,
    build_reconstructed_snapshot,
    extract_close_prices,
)


class YFinanceBackfillTests(unittest.TestCase):
    def test_extract_close_from_ticker_then_field_multiindex(self):
        index = pd.to_datetime(["2026-12-07", "2026-12-08"])
        columns = pd.MultiIndex.from_tuples(
            [
                ("AAPL", "Open"), ("AAPL", "Close"),
                ("MSFT", "Open"), ("MSFT", "Close"),
            ]
        )
        frame = pd.DataFrame(
            [[99, 100, 199, 200], [101, 102, 201, 202]],
            index=index,
            columns=columns,
        )
        prices = extract_close_prices(frame, ["AAPL", "MSFT"])
        self.assertEqual(prices["AAPL"]["2026-12-07"], 100.0)
        self.assertEqual(prices["MSFT"]["2026-12-08"], 202.0)

    def test_extract_close_from_field_then_ticker_multiindex(self):
        index = pd.to_datetime(["2026-12-07"])
        columns = pd.MultiIndex.from_tuples(
            [("Close", "AAPL"), ("Close", "MSFT")]
        )
        frame = pd.DataFrame([[100, 200]], index=index, columns=columns)
        prices = extract_close_prices(frame, ["AAPL", "MSFT"])
        self.assertEqual(prices["AAPL"]["2026-12-07"], 100.0)
        self.assertEqual(prices["MSFT"]["2026-12-07"], 200.0)

    def test_rebuild_uses_historical_close_and_frozen_seed_fundamentals(self):
        seed = pd.DataFrame([{
            "ticker": "AAPL",
            "price": 250.0,
            "dividend": 1.0,
            "mktcap": 2_500_000_000.0,
            "shares": 10_000_000.0,
            "bvps": 20.0,
            "sector": "Technology",
            "name": "Apple Inc.",
            "FE1": 12.0,
            "g2": 0.08,
            "icc_method": "forecast_icc",
            "ICC": 0.07,
            "bm": 0.08,
            "date": "2026-12-04",
        }])
        prices = {"AAPL": {"2026-12-07": 240.0}}
        rebuilt = build_reconstructed_snapshot(
            seed,
            prices,
            date(2026, 12, 7),
            seed_date="2026-12-04",
            seed_path="data/202612/icc_live_usall_2026_1204.csv",
        )
        self.assertEqual(len(rebuilt), 1)
        row = rebuilt.iloc[0]
        self.assertEqual(row["price"], 240.0)
        self.assertEqual(row["mktcap"], 2_400_000_000.0)
        self.assertEqual(row["FE1"], 12.0)
        self.assertEqual(row["g2"], 0.08)
        self.assertEqual(row["icc_method"], BACKCAST_METHOD)
        self.assertEqual(row["data_status"], "reconstructed_backcast")
        self.assertEqual(row["fundamentals_asof"], "2026-12-04")

    def test_site_method_discloses_backcast(self):
        frame = pd.DataFrame({
            "data_status": ["reconstructed_backcast", "reconstructed_backcast"],
            "fundamentals_asof": ["2026-12-04", "2026-12-04"],
        })
        method = snapshot_method(SimpleNamespace(df=frame))
        self.assertIn("YFinance", method)
        self.assertIn("2026-12-04", method)


if __name__ == "__main__":
    unittest.main()
