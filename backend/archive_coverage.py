"""Append daily ICC coverage diagnostics to the dedicated archive branch."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path


DIAGNOSTICS_RE = re.compile(
    r"^[a-z0-9_]+_(?:diagnostics|coverage_summary)_(\d{4})_(\d{4})\.(?:csv|json)$"
)
UNIVERSE_RE = re.compile(
    r"^us_universe_(?:candidates|summary)_(\d{4})(\d{2})(\d{2})_\d{6}\.(?:csv|json)$"
)


def coverage_month(filename: str) -> str:
    """Return YYYY-MM from one of the known coverage artifact names."""
    match = DIAGNOSTICS_RE.fullmatch(filename)
    if match:
        year, month_day = match.groups()
        month, day = int(month_day[:2]), int(month_day[2:])
    else:
        match = UNIVERSE_RE.fullmatch(filename)
        if not match:
            raise ValueError(f"Unrecognized coverage artifact name: {filename}")
        year, month, day = match.groups()
        month, day = int(month), int(day)
    dt.date(int(year), month, day)
    return f"{year}-{month:02d}"


def git_blob_sha1(data: bytes) -> str:
    """Compute Git's SHA-1 object ID for a blob."""
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def _safe_archive_path(root: Path, relative: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe coverage archive path: {relative}")
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Coverage archive path escapes archive root: {relative}")
    return path


def archive_coverage(
    source_dir: Path,
    archive_root: Path,
    *,
    source_commit: str = "",
) -> dict[str, int]:
    """Append new coverage files without overwriting existing archived evidence."""
    source_dir = Path(source_dir)
    archive_root = Path(archive_root)
    manifest_path = archive_root / "coverage_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing coverage archive manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), list):
        raise ValueError("Unsupported or malformed coverage archive manifest")

    records = manifest["files"]
    by_archive = {}
    total_bytes = 0
    manifest_changed = False
    for record in records:
        archive_rel = str(record.get("archive_path") or "")
        path = _safe_archive_path(archive_root, archive_rel)
        if not path.is_file():
            raise ValueError(f"Coverage archive file is missing: {archive_rel}")
        data = path.read_bytes()
        blob_sha = git_blob_sha1(data)
        sha256 = hashlib.sha256(data).hexdigest()
        if blob_sha != record.get("git_blob_sha"):
            raise ValueError(f"Coverage archive Git blob SHA mismatch: {archive_rel}")
        if int(record.get("bytes", -1)) != len(data):
            raise ValueError(f"Coverage archive byte count mismatch: {archive_rel}")
        if record.get("sha256") and record["sha256"] != sha256:
            raise ValueError(f"Coverage archive SHA-256 mismatch: {archive_rel}")
        if not record.get("sha256"):
            record["sha256"] = sha256
            manifest_changed = True
        by_archive[archive_rel] = record
        total_bytes += len(data)

    new_files = 0
    source_files = sorted(p for p in source_dir.iterdir() if p.is_file()) if source_dir.exists() else []
    for source in source_files:
        if source.suffix.lower() not in {".csv", ".json"}:
            raise ValueError(f"Unexpected coverage artifact extension: {source.name}")
        month = coverage_month(source.name)
        data = source.read_bytes()
        if not data:
            raise ValueError(f"Empty coverage artifact: {source}")
        blob_sha = git_blob_sha1(data)
        sha256 = hashlib.sha256(data).hexdigest()
        source_rel = f"data/coverage/{source.name}"

        same_source = [
            r for r in records
            if r.get("source_path") == source_rel and r.get("sha256") == sha256
        ]
        if same_source:
            continue

        revision = 0
        while True:
            name = source.name if revision == 0 else f"{source.stem}_r{revision}{source.suffix}"
            archive_rel = f"data/coverage/{month}/{name}"
            existing = by_archive.get(archive_rel)
            destination = _safe_archive_path(archive_root, archive_rel)
            if existing:
                if existing.get("git_blob_sha") == blob_sha:
                    break
                revision += 1
                continue
            if destination.exists():
                existing_data = destination.read_bytes()
                if git_blob_sha1(existing_data) == blob_sha:
                    record = {
                        "source_path": source_rel,
                        "archive_path": archive_rel,
                        "git_blob_sha": blob_sha,
                        "sha256": sha256,
                        "bytes": len(data),
                        "month": month,
                        "source_commit": source_commit,
                    }
                    records.append(record)
                    by_archive[archive_rel] = record
                    total_bytes += len(data)
                    new_files += 1
                    manifest_changed = True
                    break
                revision += 1
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".tmp")
            temporary.write_bytes(data)
            temporary.replace(destination)
            record = {
                "source_path": source_rel,
                "archive_path": archive_rel,
                "git_blob_sha": blob_sha,
                "sha256": sha256,
                "bytes": len(data),
                "month": month,
                "source_commit": source_commit,
            }
            records.append(record)
            by_archive[archive_rel] = record
            total_bytes += len(data)
            new_files += 1
            manifest_changed = True
            break

    if manifest_changed:
        manifest["files"] = sorted(records, key=lambda r: str(r.get("archive_path") or ""))
        manifest["file_count"] = len(records)
        manifest["total_bytes"] = total_bytes
        if new_files:
            manifest["last_source_commit"] = source_commit or manifest.get("last_source_commit", "")
        manifest["updated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        temporary_manifest = manifest_path.with_suffix(".json.tmp")
        temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary_manifest.replace(manifest_path)
    return {"new_files": new_files, "file_count": len(records), "total_bytes": total_bytes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--source-commit", default=os.environ.get("GITHUB_SHA", ""))
    args = parser.parse_args()
    result = archive_coverage(args.source_dir, args.archive_root, source_commit=args.source_commit)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
