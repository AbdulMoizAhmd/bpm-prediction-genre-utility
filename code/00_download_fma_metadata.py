from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"
SHA1 = "f0df49ffe5f2a6008d7dc83c6915b31835dfe733"


def sha1sum(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the official FMA metadata/features archive.")
    parser.add_argument("--dest", default="external", help="Destination directory")
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()

    dest = Path(args.dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "fma_metadata.zip"
    extract_dir = dest / "fma_metadata"

    if (extract_dir / "features.csv").exists() and (extract_dir / "echonest.csv").exists() and (extract_dir / "tracks.csv").exists():
        print(f"FMA metadata already present: {extract_dir}")
        return 0

    print("Downloading the official FMA metadata archive (~342 MiB)...")
    print(URL)
    try:
        with urllib.request.urlopen(URL) as response, zip_path.open("wb") as out:
            total = int(response.headers.get("Content-Length", "0") or 0)
            read = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                read += len(chunk)
                if total:
                    print(f"\r{100*read/total:5.1f}%", end="", flush=True)
            print()
    except Exception as exc:
        print("\nAutomatic download failed.", file=sys.stderr)
        print("Open the official FMA repository README and download fma_metadata.zip manually:", file=sys.stderr)
        print("https://github.com/mdeff/fma", file=sys.stderr)
        print(f"Then place it at: {zip_path}", file=sys.stderr)
        print(f"Reason: {exc}", file=sys.stderr)
        return 2

    digest = sha1sum(zip_path)
    if digest != SHA1:
        print(f"SHA1 mismatch: expected {SHA1}, got {digest}", file=sys.stderr)
        return 3
    print("Checksum verified.")

    print("Extracting...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)

    if not (extract_dir / "features.csv").exists():
        # Some unzip tools/layouts can produce a nested path; locate and normalize it.
        candidates = list(dest.rglob("features.csv"))
        if candidates:
            source_dir = candidates[0].parent
            if source_dir != extract_dir:
                extract_dir.mkdir(exist_ok=True)
                for name in ["features.csv", "echonest.csv", "tracks.csv", "genres.csv"]:
                    p = source_dir / name
                    if p.exists():
                        shutil.copy2(p, extract_dir / name)

    required = [extract_dir / n for n in ("features.csv", "echonest.csv", "tracks.csv")]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print("Archive extracted, but required files were not found:", *missing, sep="\n- ", file=sys.stderr)
        return 4

    if not args.keep_zip:
        zip_path.unlink(missing_ok=True)

    print(f"Ready: {extract_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
