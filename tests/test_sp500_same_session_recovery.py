"""Regression tests for same-session S&P 500 recovery during Yahoo HTTP 401 outages."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from backend.snapshot_store import atomic_csv, find_raw
from run_daily_icc import same_session_index_subset
from backend import recover_sp500_from_usall


DAY = "2026-12-17"
SYMBOLS = [f"T{i:04d}" for i in range(500)]
EXTRA = [f"EXTRA{i:04d}" for i in range(850)]


def make_usall(day: str, count: int, sp_count: int = 425) -> pd.DataFrame:
    return pd.DataFrame({
        "ticker": (SYMBOLS[:sp_count] + EXTRA + SYMBOLS[sp_count:])[:count],
        "mktcap": [1_000_000_000] * count,
        "ICC": [0.08] * count,
        "date": [day] * count,
        "price": [100.] * count,
        "FE1": [5.] * count,
        "g2": [0.05] * count,
    })


class SameSessionRecoveryTests(unittest.TestCase):
    def test_same_session_subsetting_with_at_least_eighty_percent_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_csv(root / "202612/icc_live_usall_2026_1217.csv", make_usall(DAY, 1075))
            panel = same_session_index_subset(root, DAY, SYMBOLS)
            self.assertIsNotNone(panel)
            self.assertEqual(len(panel), 425)
            self.assertEqual(set(panel["date"]), {DAY})

    def test_low_coverage_never_publishes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_csv(root / "202612/icc_live_usall_2026_1217.csv", make_usall(DAY, 1075, sp_count=190))
            self.assertIsNone(same_session_index_subset(root, DAY, SYMBOLS))

    def test_old_session_is_not_relabelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_csv(root / "202612/icc_live_usall_2026_1216.csv", make_usall("2026-12-16", 1075))
            self.assertIsNone(same_session_index_subset(root, DAY, SYMBOLS))

    def test_recovery_is_immutable_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_csv(root / "202612/icc_live_usall_2026_1217.csv", make_usall(DAY, 1075))
            with patch.object(recover_sp500_from_usall, "DATA", root), patch(
                "backend.market_calendar.latest_completed_session_date", return_value=pd.Timestamp(DAY).date()
            ), patch(
                "backend.recover_sp500_from_usall.latest_completed_session_date",
                return_value=pd.Timestamp(DAY).date()
            ), patch(
                "backend.recover_sp500_from_usall._index_tickers", return_value=SYMBOLS
            ):
                self.assertEqual(recover_sp500_from_usall.recover(DAY), "saved")
                path = find_raw(root, "sp500", DAY)[0]
                original = path.read_bytes()
                self.assertEqual(recover_sp500_from_usall.recover(DAY), "preserved")
                self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
