from datetime import date, datetime
import unittest
from zoneinfo import ZoneInfo

from backend.market_calendar import is_market_open, latest_completed_session_date

ET = ZoneInfo("America/New_York")


class MarketCalendarTests(unittest.TestCase):
    def test_intraday_run_uses_previous_completed_close(self):
        now = datetime(2026, 12, 15, 10, 33, tzinfo=ET)
        self.assertTrue(is_market_open(now))
        self.assertEqual(latest_completed_session_date(now), date(2026, 12, 14))

    def test_after_close_uses_current_session(self):
        now = datetime(2026, 12, 15, 17, 30, tzinfo=ET)
        self.assertFalse(is_market_open(now))
        self.assertEqual(latest_completed_session_date(now), date(2026, 12, 15))

    def test_weekend_uses_previous_friday(self):
        now = datetime(2026, 12, 19, 12, 0, tzinfo=ET)
        self.assertFalse(is_market_open(now))
        self.assertEqual(latest_completed_session_date(now), date(2026, 12, 18))

    def test_thanksgiving_holiday_uses_previous_session(self):
        now = datetime(2026, 11, 26, 17, 0, tzinfo=ET)
        self.assertFalse(is_market_open(now))
        self.assertEqual(latest_completed_session_date(now), date(2026, 11, 25))

    def test_early_close_is_respected(self):
        now = datetime(2026, 11, 27, 13, 15, tzinfo=ET)
        self.assertFalse(is_market_open(now))
        self.assertEqual(latest_completed_session_date(now), date(2026, 11, 27))


if __name__ == "__main__":
    unittest.main()
