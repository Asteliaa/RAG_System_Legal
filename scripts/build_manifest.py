#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from scripts.data import build_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dataset manifest")
    parser.add_argument(
        "--documents", default="data/processed/documents.jsonl")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--output", default="data/processed/manifest.json")
    parser.add_argument("--dataset-version", default="v2_hgb")
    parser.add_argument("--index-version", default="v2_hgb")
    parser.add_argument("--chunk-size", type=int, default=80)
    parser.add_argument("--overlap", type=int, default=20)
    args = parser.parse_args()

    build_manifest(
        Path(args.documents),
        Path(args.chunks),
        Path(args.output),
        args.dataset_version,
        args.index_version,
        args.chunk_size,
        args.overlap,
    )


if __name__ == "__main__":
    main()
