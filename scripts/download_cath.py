#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "requests",
#     "tqdm",
# ]
# ///
"""
Download the Ingraham CATH dataset for protein structure training.

Usage:
    uv run scripts/download_cath.py

Source: https://people.csail.mit.edu/ingraham/graph-protein-design/data/cath/
"""

from pathlib import Path

import requests
from tqdm import tqdm

BASE_URL = "https://people.csail.mit.edu/ingraham/graph-protein-design/data/cath"

FILES = [
    "chain_set.jsonl",
    "chain_set_splits.json",
]


def download_file(url: str, dest: Path, chunk_size: int = 8192) -> None:
    """Download a file with progress bar."""
    if dest.exists():
        print(f"  Already exists: {dest.name}")
        return

    print(f"  Downloading: {dest.name}")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))

    with open(dest, "wb") as f:
        with tqdm(total=total_size, unit="B", unit_scale=True) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                f.write(chunk)
                pbar.update(len(chunk))


def main():
    data_dir = Path(__file__).parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading CATH dataset to {data_dir}/\n")

    for filename in FILES:
        url = f"{BASE_URL}/{filename}"
        dest = data_dir / filename
        download_file(url, dest)

    # Print summary
    print("\nDownload complete!")
    print("\nFiles:")
    for filename in FILES:
        filepath = data_dir / filename
        if filepath.exists():
            size_mb = filepath.stat().st_size / (1024 * 1024)
            print(f"  {filename}: {size_mb:.2f} MB")

    # Quick preview of the data
    print("\nPreview of chain_set.jsonl:")
    import json

    with open(data_dir / "chain_set.jsonl") as f:
        for i, line in enumerate(f):
            if i >= 3:
                break
            entry = json.loads(line)
            print(f"  {entry['name']}: {len(entry['seq'])} residues")

    # Show split info
    print("\nSplit information:")
    with open(data_dir / "chain_set_splits.json") as f:
        splits = json.load(f)
        for split_name, pdb_ids in splits.items():
            print(f"  {split_name}: {len(pdb_ids)} proteins")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
