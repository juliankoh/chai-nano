#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "transformers",
#     "safetensors",
# ]
# ///
"""
Download ESM-2 model and convert to safetensors format for NanoFold.

This script downloads the ESM-2 8M parameter model from Hugging Face
and converts it to the safetensors format expected by the Rust implementation.

Usage: uv run scripts/download_model.py
"""

from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import EsmModel, EsmTokenizer


def main():
    model_name = "facebook/esm2_t6_8M_UR50D"
    output_dir = Path(__file__).parent.parent / "web" / "models"
    output_path = output_dir / "esm2_t6_8M_UR50D.safetensors"

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {model_name}...")
    model = EsmModel.from_pretrained(model_name)
    tokenizer = EsmTokenizer.from_pretrained(model_name)

    print("Model config:")
    print(f"  Hidden size: {model.config.hidden_size}")
    print(f"  Num layers: {model.config.num_hidden_layers}")
    print(f"  Num attention heads: {model.config.num_attention_heads}")
    print(f"  Vocab size: {model.config.vocab_size}")

    # Get state dict and rename keys to match our Rust implementation
    state_dict = model.state_dict()

    # Print original keys for debugging
    print("\nOriginal weight keys (first 20):")
    for i, key in enumerate(list(state_dict.keys())[:20]):
        print(f"  {key}: {state_dict[key].shape}")

    # The HuggingFace ESM model uses slightly different naming
    # We need to map from HF format to our expected format
    renamed_dict = {}
    for key, value in state_dict.items():
        new_key = key
        # Add "esm." prefix if not present
        if not new_key.startswith("esm."):
            new_key = "esm." + new_key
        renamed_dict[new_key] = value

    print(f"\nSaving to {output_path}...")
    save_file(renamed_dict, output_path)

    file_size = output_path.stat().st_size / (1024 * 1024)
    print(f"Model saved! Size: {file_size:.2f} MB")

    # Also save tokenizer vocab for reference
    vocab_path = output_dir / "vocab.txt"
    with open(vocab_path, "w") as f:
        for token, idx in sorted(tokenizer.get_vocab().items(), key=lambda x: x[1]):
            f.write(f"{idx}\t{token}\n")
    print(f"Vocab saved to {vocab_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
