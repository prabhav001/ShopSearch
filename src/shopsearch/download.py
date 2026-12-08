"""Step 1.1: download the Shopping Queries Dataset files.

The parquet files are stored with Git LFS in github.com/amazon-science/esci-data, so they are
fetched from GitHub's LFS media host. Checksums pin the exact files the results were made with.

    python -m shopsearch.download
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

from shopsearch.paths import raw_dir

LFS_BASE = "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/"
RAW_BASE = (
    "https://raw.githubusercontent.com/amazon-science/esci-data/main/shopping_queries_dataset/"
)

# name -> (url, sha256, size in bytes); checked on 2026-12-08
FILES: dict[str, tuple[str, str, int]] = {
    "shopping_queries_dataset_examples.parquet": (
        LFS_BASE + "shopping_queries_dataset_examples.parquet",
        "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
        51_286_808,
    ),
    "shopping_queries_dataset_products.parquet": (
        LFS_BASE + "shopping_queries_dataset_products.parquet",
        "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265",
        1_108_857_465,
    ),
    "shopping_queries_dataset_sources.csv": (
        RAW_BASE + "shopping_queries_dataset_sources.csv",
        "a5fed8ecc016443de40bf3c63098f0e3f23bbe4daa4236f1c38b8c3184778c50",
        1_682_802,
    ),
}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:  # noqa: S310 (fixed https URLs)
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.replace(dest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download again even if present")
    args = parser.parse_args(argv)

    out = raw_dir()
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, (url, digest, size) in FILES.items():
        dest = out / name
        if args.force or not dest.exists() or dest.stat().st_size != size:
            print(f"downloading {name} ({size / 1e6:,.0f} MB)")
            fetch(url, dest)
        actual = sha256(dest)
        status = "ok" if actual == digest else f"CHECKSUM MISMATCH ({actual})"
        ok &= actual == digest
        print(f"{name}: {status}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
