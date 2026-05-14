#!/usr/bin/env python
"""Export a model-only state dict from a distillation checkpoint."""

from __future__ import annotations

import argparse

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    torch.save(checkpoint.get("model", checkpoint), args.output)


if __name__ == "__main__":
    main()
