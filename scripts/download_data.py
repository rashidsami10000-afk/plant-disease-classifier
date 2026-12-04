"""Download the PlantVillage colour images and the official train/test split.

The dataset lives in a 2.1 GB GitHub repository, which is awkward to clone on a slow
connection and keeps a second copy of every image inside `.git`. This script instead
fetches the 54,305 colour images directly, skipping anything already on disk, and writes
`data/split.csv` with the split published alongside the dataset.

Usage:
    python scripts/download_data.py --workers 24
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

IMAGE_ROOT = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/"
SPLIT_ROOT = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/splits/"
SPLIT_FILES = {"color_train.txt": "train", "color_test.txt": "test"}

_counter = {"downloaded": 0, "present": 0, "failed": 0}


def make_session(pool_size: int) -> requests.Session:
    session = requests.Session()
    retry = Retry(total=4, backoff_factor=0.6, status_forcelist=(429, 500, 502, 503, 504))
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=retry)
    session.mount("https://", adapter)
    session.headers["User-Agent"] = "plant-disease-classifier/0.1"
    return session


def fetch_splits(data_dir: Path) -> list[tuple[str, str, str]]:
    """Return (class_name, filename, split) for every colour image."""
    entries: list[tuple[str, str, str]] = []
    session = make_session(4)

    for name, split in SPLIT_FILES.items():
        dest = data_dir / name
        if not dest.exists():
            print(f"downloading {name}")
            response = session.get(SPLIT_ROOT + name, timeout=120)
            response.raise_for_status()
            dest.write_bytes(response.content)
        for line in dest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("/")
            if len(parts) != 4:
                raise ValueError(f"unexpected split line: {line!r}")
            entries.append((parts[2], parts[3], split))

    return entries


def download_one(session: requests.Session, root: Path, class_name: str, filename: str) -> str:
    """Return "present", "downloaded" or "failed"."""
    dest = root / class_name / filename
    if dest.exists() and dest.stat().st_size > 0:
        return "present"

    url = IMAGE_ROOT + "raw/color/" + requests.utils.quote(f"{class_name}/{filename}")
    try:
        response = session.get(url, timeout=60)
        response.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(response.content)
        with Image.open(dest) as img:
            img.verify()
        return "downloaded"
    except Exception:
        dest.unlink(missing_ok=True)
        return "failed"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0, help="only fetch the first N images")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    image_root = data_dir / "color"
    data_dir.mkdir(parents=True, exist_ok=True)

    entries = fetch_splits(data_dir)

    # write the full split file before any limit is applied
    split_path = data_dir / "split.csv"
    with open(split_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_name", "filename", "split"])
        writer.writerows(entries)

    if args.limit:
        entries = entries[: args.limit]
    print(f"{len(entries):,} images across {len({e[0] for e in entries})} classes")

    started = time.time()
    failures: list[tuple[str, str]] = []
    sessions = [make_session(args.workers) for _ in range(args.workers)]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_one, sessions[i % args.workers], image_root, cls, name): (cls, name)
            for i, (cls, name, _) in enumerate(entries)
        }
        for future in as_completed(futures):
            status = future.result()
            _counter[status] += 1
            if status == "failed":
                failures.append(futures[future])
            total = sum(_counter.values())
            if total % 1000 == 0:
                elapsed = time.time() - started
                print(
                    f"  {total:,}/{len(entries):,}  failed={_counter['failed']}  "
                    f"{total / max(elapsed, 1):.0f} files/s"
                )

    print(
        f"\ndone in {(time.time() - started) / 60:.1f} min  "
        f"downloaded={_counter['downloaded']:,}  present={_counter['present']:,}  "
        f"failed={_counter['failed']:,}"
    )
    if failures:
        print("failed files (rerun to retry):")
        for cls, name in failures[:20]:
            print(f"  {cls}/{name}")
        return 1

    print(f"split written to {split_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
