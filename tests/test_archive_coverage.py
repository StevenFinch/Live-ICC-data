import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from backend.archive_coverage import archive_coverage, git_blob_sha1


def empty_manifest(root: Path) -> None:
    (root / "coverage_manifest.json").write_text(json.dumps({
        "schema_version": 1,
        "archive_branch": "icc-coverage-archive",
        "files": [],
        "file_count": 0,
        "total_bytes": 0,
    }))


class CoverageArchiveTests(unittest.TestCase):
    def test_archives_daily_diagnostics_and_universe_candidates_with_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            archive = root / "archive"
            source.mkdir()
            archive.mkdir()
            empty_manifest(archive)
            diag = source / "usall_diagnostics_2026_1215.csv"
            candidates = source / "us_universe_candidates_20261215_173000.csv"
            diag.write_text("ticker,status\nAAA,ok\n")
            candidates.write_text("ticker,is_common_equity_candidate\nAAA,True\n")

            result = archive_coverage(source, archive, source_commit="a" * 40)
            manifest = json.loads((archive / "coverage_manifest.json").read_text())

            self.assertEqual(result["new_files"], 2)
            self.assertEqual(result["file_count"], 2)
            self.assertEqual(manifest["total_bytes"], diag.stat().st_size + candidates.stat().st_size)
            self.assertEqual({r["month"] for r in manifest["files"]}, {"2026-12"})
            for record in manifest["files"]:
                payload = (archive / record["archive_path"]).read_bytes()
                self.assertEqual(record["git_blob_sha"], git_blob_sha1(payload))
                self.assertEqual(record["sha256"], hashlib.sha256(payload).hexdigest())

    def test_migrates_seed_manifest_to_sha256_without_changing_archive_blob(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            archive = root / "archive"
            source.mkdir()
            archive.mkdir()
            payload = b"ticker,icc,date\nAAA,0.05,2026-05-13\n"
            relative = "data/coverage/2026-05/sp500_diagnostics_2026_0513.csv"
            stored = archive / relative
            stored.parent.mkdir(parents=True)
            stored.write_bytes(payload)
            (archive / "coverage_manifest.json").write_text(json.dumps({
                "schema_version": 1,
                "archive_branch": "icc-coverage-archive",
                "files": [{
                    "source_path": "data/coverage/sp500_diagnostics_2026_0513.csv",
                    "archive_path": relative,
                    "git_blob_sha": git_blob_sha1(payload),
                    "bytes": len(payload),
                    "month": "2026-05",
                }],
            }))

            result = archive_coverage(source, archive)
            manifest = json.loads((archive / "coverage_manifest.json").read_text())

            self.assertEqual(result["new_files"], 0)
            self.assertEqual(manifest["files"][0]["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(stored.read_bytes(), payload)

    def test_archive_is_idempotent_and_preserves_conflicting_reruns(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            archive = root / "archive"
            source.mkdir()
            archive.mkdir()
            empty_manifest(archive)
            item = source / "sp500_coverage_summary_2026_1215.json"
            item.write_text('{"date":"2026-12-15","n":1}\n')

            first = archive_coverage(source, archive, source_commit="b" * 40)
            second = archive_coverage(source, archive, source_commit="b" * 40)
            self.assertEqual(first["new_files"], 1)
            self.assertEqual(second["new_files"], 0)

            item.write_text('{"date":"2026-12-15","n":2}\n')
            third = archive_coverage(source, archive, source_commit="c" * 40)
            manifest = json.loads((archive / "coverage_manifest.json").read_text())
            self.assertEqual(third["new_files"], 1)
            self.assertTrue((archive / "data/coverage/2026-12/sp500_coverage_summary_2026_1215_r1.json").is_file())
            self.assertEqual(len(manifest["files"]), 2)

    def test_archive_fails_closed_when_existing_file_is_tampered(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            archive = root / "archive"
            source.mkdir()
            archive.mkdir()
            empty_manifest(archive)
            item = source / "usall_diagnostics_2026_1215.csv"
            item.write_text("ticker,status\nAAA,ok\n")
            archive_coverage(source, archive)
            stored = archive / "data/coverage/2026-12/usall_diagnostics_2026_1215.csv"
            stored.write_text("tampered\n")
            with self.assertRaisesRegex(ValueError, "SHA"):
                archive_coverage(source, archive)

    def test_unrecognized_filename_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            archive = root / "archive"
            source.mkdir()
            archive.mkdir()
            empty_manifest(archive)
            (source / "unexpected.csv").write_text("x\n")
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                archive_coverage(source, archive)


if __name__ == "__main__":
    unittest.main()
