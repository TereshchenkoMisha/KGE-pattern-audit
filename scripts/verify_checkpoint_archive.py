"""Verify the published ZIP and optionally restore only its matching final weights."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

MANIFEST = Path(__file__).resolve().parents[1] / "checkpoints/final/manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive(archive_path: Path, manifest: dict, output_root: Path | None = None) -> dict:
    archive_path = Path(archive_path)
    if archive_path.stat().st_size != manifest["archive"]["bytes"]:
        raise ValueError("Archive size differs from the published manifest")
    if sha256_file(archive_path) != manifest["archive"]["sha256"]:
        raise ValueError("Archive SHA-256 differs from the published manifest")
    expected = {}
    for row in manifest["files"]:
        path = PurePosixPath(row["path"])
        if (path.is_absolute() or ".." in path.parts or path.suffix != ".pt"
                or path.parts[:2] != ("checkpoints", "final")):
            raise ValueError(f"Invalid manifest weight path: {row['path']}")
        if row["path"] in expected:
            raise ValueError("Duplicate manifest weight path")
        expected[row["path"]] = row

    restored = skipped = 0
    with zipfile.ZipFile(archive_path) as archive:
        members = [item for item in archive.infolist()
                   if item.filename.endswith(".pt") and not item.filename.startswith("__MACOSX/")]
        if len(members) != len(expected) or {item.filename for item in members} != set(expected):
            raise ValueError("Archive has missing, extra or duplicate weight files")
        for item in members:
            row = expected[item.filename]
            if item.file_size != row["bytes"]:
                raise ValueError(f"Incorrect weight size: {item.filename}")
            digest = hashlib.sha256()
            with archive.open(item) as file:
                for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != row["sha256"]:
                raise ValueError(f"Incorrect weight SHA-256: {item.filename}")

        if output_root is not None:
            root = Path(output_root).resolve()
            destinations = {}
            # Validate every destination before writing any file. Existing models are preserved.
            for name, row in expected.items():
                destination = (root / name).resolve()
                if not destination.is_relative_to(root):
                    raise ValueError(f"Weight destination escapes the output root: {name}")
                if destination.exists():
                    if not destination.is_file() or sha256_file(destination) != row["sha256"]:
                        raise FileExistsError(f"Existing weight differs; preserve it before restoring: {destination}")
                    skipped += 1
                else:
                    destinations[name] = destination
            for name, destination in destinations.items():
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".restore.tmp", delete=False) as file:
                    temporary = Path(file.name)
                    try:
                        with archive.open(name) as source:
                            shutil.copyfileobj(source, file, length=8 * 1024 * 1024)
                    except BaseException:
                        file.close()
                        temporary.unlink(missing_ok=True)
                        raise
                try:
                    if sha256_file(temporary) != expected[name]["sha256"]:
                        raise ValueError(f"Restored weight hash differs: {name}")
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
                restored += 1
    return {"verified_weights": len(expected), "restored": restored, "already_matching": skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--extract", action="store_true", help="Restore weights after all hashes pass")
    parser.add_argument("--output-root", type=Path, default=Path("."))
    args = parser.parse_args()
    result = verify_archive(args.archive, json.loads(args.manifest.read_text(encoding="utf-8")),
                            args.output_root if args.extract else None)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
