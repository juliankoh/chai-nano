"""
PyTorch Dataset for CATH protein structure data.

Loads pre-processed coordinates and ESM-2 embeddings.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader


class CATHDataset(Dataset):
    """
    Dataset for CATH protein structures with pre-computed ESM-2 embeddings.

    Each sample contains:
    - embeddings: ESM-2 embeddings [seq_len, 480]
    - coords: Scaled Cα coordinates [seq_len, 3]
    - length: Sequence length
    - name: Protein identifier
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        max_samples: int | None = None,
    ):
        """
        Args:
            data_dir: Path to data/processed directory
            split: One of "train", "validation", "test"
            max_samples: Optional limit on number of samples (for debugging)
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.coords_dir = self.data_dir / "coords"
        self.embeddings_dir = self.data_dir / "embeddings"

        # Load metadata
        with open(self.data_dir / "metadata.json") as f:
            all_metadata = json.load(f)

        # Filter by split
        self.samples = [m for m in all_metadata if m["split"] == split]

        if max_samples is not None:
            self.samples = self.samples[:max_samples]

        print(f"CATHDataset: {split} split, {len(self.samples)} samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        name = sample["name"]

        # Load pre-computed data
        coords = np.load(self.coords_dir / f"{name}.npy")
        embeddings = np.load(self.embeddings_dir / f"{name}.npy")

        return {
            "name": name,
            "coords": torch.from_numpy(coords).float(),
            "embeddings": torch.from_numpy(embeddings).float(),
            "length": sample["length"],
        }


def collate_fn(batch: list[dict]) -> dict:
    """
    Collate function for variable-length sequences.

    Pads sequences to the maximum length in the batch.
    Returns a mask for valid positions.

    Args:
        batch: List of samples from CATHDataset

    Returns:
        Batched tensors with padding
    """
    # Get max length in batch
    lengths = [sample["length"] for sample in batch]
    max_len = max(lengths)

    batch_size = len(batch)
    emb_dim = batch[0]["embeddings"].shape[1]

    # Initialize padded tensors
    coords = torch.zeros(batch_size, max_len, 3)
    embeddings = torch.zeros(batch_size, max_len, emb_dim)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

    names = []

    for i, sample in enumerate(batch):
        length = sample["length"]
        coords[i, :length] = sample["coords"]
        embeddings[i, :length] = sample["embeddings"]
        mask[i, :length] = True
        names.append(sample["name"])

    return {
        "coords": coords,
        "embeddings": embeddings,
        "mask": mask,
        "lengths": torch.tensor(lengths),
        "names": names,
    }


def get_dataloader(
    data_dir: str | Path,
    split: str = "train",
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    max_samples: int | None = None,
    pin_memory: bool = False,
) -> DataLoader:
    """
    Create a DataLoader for the CATH dataset.

    Args:
        data_dir: Path to data/processed directory
        split: One of "train", "validation", "test"
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        max_samples: Optional limit on samples
        pin_memory: Whether to pin memory (set False for MPS)

    Returns:
        DataLoader instance
    """
    dataset = CATHDataset(
        data_dir=data_dir,
        split=split,
        max_samples=max_samples,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
    )


if __name__ == "__main__":
    # Quick test
    from pathlib import Path

    data_dir = Path(__file__).parent.parent / "data" / "processed"

    # Test dataset
    dataset = CATHDataset(data_dir, split="train", max_samples=10)
    print(f"\nDataset length: {len(dataset)}")

    sample = dataset[0]
    print(f"\nSample keys: {sample.keys()}")
    print(f"  name: {sample['name']}")
    print(f"  coords shape: {sample['coords'].shape}")
    print(f"  embeddings shape: {sample['embeddings'].shape}")
    print(f"  length: {sample['length']}")

    # Test dataloader
    print("\nTesting DataLoader...")
    loader = get_dataloader(data_dir, split="train", batch_size=4, max_samples=10)

    batch = next(iter(loader))
    print(f"\nBatch keys: {batch.keys()}")
    print(f"  coords shape: {batch['coords'].shape}")
    print(f"  embeddings shape: {batch['embeddings'].shape}")
    print(f"  mask shape: {batch['mask'].shape}")
    print(f"  lengths: {batch['lengths']}")
    print(f"  names: {batch['names']}")
