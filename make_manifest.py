#!/usr/bin/env python
"""Create a CSV image manifest for repro/train_distillation.py."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Directory containing images")
    parser.add_argument("--output", required=True, help="CSV path to write")
    parser.add_argument("--absolute", action="store_true", help="Write absolute paths instead of paths relative to root")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    paths = sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path"])
        writer.writeheader()
        for path in paths:
            writer.writerow({"path": str(path if args.absolute else path.relative_to(root))})

    print(f"wrote {len(paths)} image paths to {output}")


if __name__ == "__main__":
    main()
