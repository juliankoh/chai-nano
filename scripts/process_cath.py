#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "transformers",
#     "safetensors",
#     "numpy",
#     "tqdm",
# ]
# ///
"""
Process CATH dataset: filter, extract coordinates, and cache ESM-2 embeddings.

Usage:
    uv run scripts/process_cath.py                    # Process with 35M model (default)
    uv run scripts/process_cath.py --model small      # Process with 8M model
    uv run scripts/process_cath.py --model medium     # Process with 35M model
    uv run scripts/process_cath.py --max-proteins 100 # Limit for testing

Outputs:
    data/processed/
        metadata.json       # List of {name, seq, split, length}
        coords/{name}.npy   # [seq_len, 3] scaled Cα coordinates
        embeddings/{name}.npy  # [seq_len, hidden_dim] ESM-2 embeddings
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import EsmModel, EsmTokenizer


MODELS = {
    "small": "facebook/esm2_t6_8M_UR50D",
    "medium": "facebook/esm2_t12_35M_UR50D",
}

MIN_LENGTH = 40
MAX_LENGTH = 128
COORD_SCALE = 10.0


def load_cath_dataset(data_dir: Path) -> tuple[list[dict], dict[str, list[str]]]:
    """Load CATH dataset and splits."""
    chain_set_path = data_dir / "chain_set.jsonl"
    splits_path = data_dir / "chain_set_splits.json"

    if not chain_set_path.exists():
        raise FileNotFoundError(
            f"CATH dataset not found at {chain_set_path}. "
            "Run: uv run scripts/download_cath.py"
        )

    # Load all entries
    entries = []
    with open(chain_set_path) as f:
        for line in f:
            entries.append(json.loads(line))

    # Load splits
    with open(splits_path) as f:
        splits = json.load(f)

    return entries, splits


def extract_ca_coords(entry: dict) -> np.ndarray | None:
    """
    Extract Cα coordinates from CATH entry.

    The coords field is structured as:
    {
        "N": [[x, y, z], ...],
        "CA": [[x, y, z], ...],
        "C": [[x, y, z], ...],
        "O": [[x, y, z], ...]
    }

    Returns [seq_len, 3] array or None if invalid.
    """
    coords = entry.get("coords")
    if coords is None:
        return None

    # Handle different possible formats
    if isinstance(coords, dict):
        ca_coords = coords.get("CA")
    elif isinstance(coords, list):
        # Some entries might have coords as list of [N, CA, C, O] per residue
        # In that case, CA is index 1
        try:
            ca_coords = [residue[1] for residue in coords]
        except (IndexError, TypeError):
            return None
    else:
        return None

    if ca_coords is None:
        return None

    ca_array = np.array(ca_coords, dtype=np.float32)

    # Validate shape
    if ca_array.ndim != 2 or ca_array.shape[1] != 3:
        return None

    # Check for NaN or invalid values
    if np.isnan(ca_array).any() or np.isinf(ca_array).any():
        return None

    return ca_array


def normalize_coords(coords: np.ndarray) -> np.ndarray:
    """Center and scale coordinates."""
    # Center at origin
    centered = coords - coords.mean(axis=0, keepdims=True)
    # Scale down
    scaled = centered / COORD_SCALE
    return scaled


def get_split_for_protein(name: str, splits: dict[str, list[str]]) -> str | None:
    """Determine which split a protein belongs to."""
    # Only check actual splits (train, validation, test), not cath_nodes
    for split_name in ["train", "validation", "test"]:
        proteins = splits.get(split_name, [])
        if isinstance(proteins, list) and name in proteins:
            return split_name
    return None


def compute_embeddings(
    sequences: list[tuple[str, str]],  # [(name, seq), ...]
    model_name: str,
    device: torch.device,
    batch_size: int = 8,
) -> dict[str, np.ndarray]:
    """Compute ESM-2 embeddings for all sequences."""
    print(f"\nLoading ESM-2 model: {model_name}")
    tokenizer = EsmTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name)
    model = model.to(device)
    model.eval()

    embeddings = {}

    print(f"Computing embeddings for {len(sequences)} sequences...")

    # Process in batches (but we'll do one at a time for variable lengths)
    with torch.no_grad():
        for name, seq in tqdm(sequences):
            inputs = tokenizer(seq, return_tensors="pt", padding=False)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model(**inputs)
            # Get hidden states, remove BOS/EOS tokens
            hidden = outputs.last_hidden_state[0, 1:-1, :].cpu().numpy()
            embeddings[name] = hidden

    return embeddings


def main():
    parser = argparse.ArgumentParser(description="Process CATH dataset")
    parser.add_argument(
        "--model",
        choices=["small", "medium"],
        default="medium",
        help="ESM-2 model size (default: medium/35M)",
    )
    parser.add_argument(
        "--max-proteins",
        type=int,
        default=None,
        help="Maximum proteins to process (for testing)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use for embeddings",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip embedding computation (just process coords)",
    )
    args = parser.parse_args()

    data_dir = Path(__file__).parent.parent / "data"
    output_dir = data_dir / "processed"
    coords_dir = output_dir / "coords"
    embeddings_dir = output_dir / "embeddings"

    # Create directories
    coords_dir.mkdir(parents=True, exist_ok=True)
    embeddings_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print("Loading CATH dataset...")
    entries, splits = load_cath_dataset(data_dir)
    print(f"Loaded {len(entries)} entries")

    # Filter and process
    print(f"\nFiltering for length {MIN_LENGTH}-{MAX_LENGTH}...")
    metadata = []
    sequences_to_embed = []
    skipped = {"length": 0, "coords": 0, "split": 0}

    for entry in tqdm(entries):
        name = entry["name"]
        seq = entry["seq"]
        length = len(seq)

        # Check length
        if not (MIN_LENGTH <= length <= MAX_LENGTH):
            skipped["length"] += 1
            continue

        # Get split
        split = get_split_for_protein(name, splits)
        if split is None:
            skipped["split"] += 1
            continue

        # Extract and validate coordinates
        ca_coords = extract_ca_coords(entry)
        if ca_coords is None:
            skipped["coords"] += 1
            continue

        # Verify coords match sequence length
        if len(ca_coords) != length:
            skipped["coords"] += 1
            continue

        # Normalize coordinates
        normalized_coords = normalize_coords(ca_coords)

        # Save coordinates
        np.save(coords_dir / f"{name}.npy", normalized_coords)

        # Track for embeddings
        sequences_to_embed.append((name, seq))

        # Add to metadata
        metadata.append({
            "name": name,
            "seq": seq,
            "split": split,
            "length": length,
        })

        # Check limit
        if args.max_proteins and len(metadata) >= args.max_proteins:
            print(f"\nReached max proteins limit: {args.max_proteins}")
            break

    print(f"\nProcessed {len(metadata)} proteins")
    print(f"Skipped: {skipped}")

    # Split statistics
    split_counts = {}
    for entry in metadata:
        split = entry["split"]
        split_counts[split] = split_counts.get(split, 0) + 1
    print(f"Split distribution: {split_counts}")

    # Save metadata
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nSaved metadata to {metadata_path}")

    # Compute embeddings
    if not args.skip_embeddings:
        device = torch.device(args.device)
        print(f"\nUsing device: {device}")

        model_name = MODELS[args.model]
        embeddings = compute_embeddings(
            sequences_to_embed,
            model_name,
            device,
        )

        # Save embeddings
        print("\nSaving embeddings...")
        for name, emb in tqdm(embeddings.items()):
            np.save(embeddings_dir / f"{name}.npy", emb)

    # Final summary
    print("\n" + "=" * 50)
    print("Processing complete!")
    print("=" * 50)
    print(f"\nOutput directory: {output_dir}")
    print(f"  metadata.json: {len(metadata)} entries")
    print(f"  coords/: {len(list(coords_dir.glob('*.npy')))} files")
    if not args.skip_embeddings:
        print(f"  embeddings/: {len(list(embeddings_dir.glob('*.npy')))} files")

    # Verify a sample
    if metadata:
        sample = metadata[0]
        sample_name = sample["name"]
        coords = np.load(coords_dir / f"{sample_name}.npy")
        print(f"\nSample verification ({sample_name}):")
        print(f"  Sequence length: {sample['length']}")
        print(f"  Coords shape: {coords.shape}")
        print(f"  Coords mean: {coords.mean():.4f}")
        print(f"  Coords std: {coords.std():.4f}")

        if not args.skip_embeddings:
            emb = np.load(embeddings_dir / f"{sample_name}.npy")
            print(f"  Embedding shape: {emb.shape}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
