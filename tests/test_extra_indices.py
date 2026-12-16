from contextlib import redirect_stdout
from datetime import date
from io import StringIO
import unittest
from unittest.mock import patch

from backend import run_extra_indices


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


if __name__ == "__main__":
    unittest.main()
