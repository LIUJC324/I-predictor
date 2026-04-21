from __future__ import annotations

"""
Resume-friendly download of Argoverse 2 Motion Forecasting archives from AWS S3.

Official archives (see https://argoverse.org/av2.html):
  train: https://s3.amazonaws.com/argoverse/datasets/av2/tars/motion-forecasting/train.tar
  val:   https://s3.amazonaws.com/argoverse/datasets/av2/tars/motion-forecasting/val.tar
  test:  https://s3.amazonaws.com/argoverse/datasets/av2/tars/motion-forecasting/test.tar

Usage:
  py -3 scripts/download_av2_motion_forecasting_tar.py --split val --output-dir ./datasets/raw/av2_motion_forecasting

Requires network access to s3.amazonaws.com. Uses HTTP Range for resume.
"""

import argparse
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URLS = {
    "train": "https://s3.amazonaws.com/argoverse/datasets/av2/tars/motion-forecasting/train.tar",
    "val": "https://s3.amazonaws.com/argoverse/datasets/av2/tars/motion-forecasting/val.tar",
    "test": "https://s3.amazonaws.com/argoverse/datasets/av2/tars/motion-forecasting/test.tar",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=sorted(URLS.keys()), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def head_content_length(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as resp:
        cl = resp.headers.get("Content-Length")
        if not cl:
            raise RuntimeError("No Content-Length in HEAD response")
        return int(cl)


def download_with_resume(url: str, dest: Path, chunk: int = 8 * 1024 * 1024) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = head_content_length(url)
    partial = dest.with_suffix(dest.suffix + ".partial")
    start = partial.stat().st_size if partial.exists() else 0
    if start > total:
        partial.unlink()
        start = 0
    if start == total:
        partial.replace(dest)
        print(f"Already complete: {dest}")
        return

    print(f"Downloading {url}\n  -> {partial}\n  total {total} bytes (resume if .partial exists)")
    delay = 2.0
    max_chunks = 5000
    for attempt in range(max_chunks):
        start = partial.stat().st_size if partial.exists() else 0
        if start >= total:
            break
        if start > total:
            raise RuntimeError(f"Partial file larger than expected: {start} > {total}")
        mode = "ab" if start else "wb"
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                with partial.open(mode) as fp:
                    while True:
                        buf = resp.read(chunk)
                        if not buf:
                            break
                        fp.write(buf)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            print(f"network pause attempt={attempt + 1}: {exc}")
            time.sleep(delay)
            delay = min(delay * 1.2, 45.0)
            continue

        got = partial.stat().st_size
        if got == total:
            break
        if got < start:
            raise RuntimeError(f"Partial shrank unexpectedly: {got} < {start}")
        print(f"resume chunk: {got}/{total} bytes ({100.0 * got / total:.1f}%)")
        time.sleep(min(delay, 5.0))
        delay = min(delay * 1.05, 20.0)
    else:
        raise RuntimeError(f"Stopped after {max_chunks} resume rounds; got {partial.stat().st_size} / {total}")

    if partial.stat().st_size != total:
        raise RuntimeError(f"Size mismatch: got {partial.stat().st_size}, expect {total}")
    partial.replace(dest)
    print(f"Saved {dest}")


def main() -> None:
    args = parse_args()
    url = URLS[args.split]
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{args.split}.tar"
    download_with_resume(url, dest)


if __name__ == "__main__":
    main()
