#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "transformers",
#     "numpy",
# ]
# ///
"""
Test ESM-2 inference and save reference outputs for Rust comparison.

Usage: uv run scripts/test_esm2.py
"""

import json
from pathlib import Path

import numpy as np
import torch
from transformers import EsmModel, EsmTokenizer


def main():
    model_name = "facebook/esm2_t6_8M_UR50D"
    output_dir = Path(__file__).parent.parent / "tests" / "fixtures"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {model_name}...")
    model = EsmModel.from_pretrained(model_name)
    tokenizer = EsmTokenizer.from_pretrained(model_name)
    model.eval()

    # Test sequences
    test_cases = [
        ("short", "MKTAY"),
        ("medium", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH"),
        ("simple", "ACDEFGHIKLMNPQRSTVWY"),  # All 20 standard amino acids
    ]

    results = {}

    for name, sequence in test_cases:
        print(f"\nTesting '{name}': {sequence[:20]}{'...' if len(sequence) > 20 else ''}")

        # Tokenize
        inputs = tokenizer(sequence, return_tensors="pt", add_special_tokens=True)
        token_ids = inputs["input_ids"][0].tolist()
        print(f"  Token IDs: {token_ids}")

        # Run inference
        with torch.no_grad():
            outputs = model(**inputs)

        embeddings = outputs.last_hidden_state[0].numpy()  # [seq_len, hidden_size]

        print(f"  Embedding shape: {embeddings.shape}")
        print(f"  First token embedding (first 10 values): {embeddings[0, :10]}")
        print(f"  Embedding mean: {embeddings.mean():.6f}")
        print(f"  Embedding std: {embeddings.std():.6f}")

        # Save results
        results[name] = {
            "sequence": sequence,
            "token_ids": token_ids,
            "embedding_shape": list(embeddings.shape),
            "embedding_mean": float(embeddings.mean()),
            "embedding_std": float(embeddings.std()),
            "first_token_first_10": embeddings[0, :10].tolist(),
            "last_token_first_10": embeddings[-1, :10].tolist(),
        }

        # Save full embeddings as binary
        np.save(output_dir / f"esm2_{name}_embeddings.npy", embeddings)

    # Save summary as JSON
    summary_path = output_dir / "esm2_reference.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nReference data saved to {output_dir}")

    # Print token mapping for verification
    print("\n" + "=" * 50)
    print("Token mapping (for Rust tokenizer verification):")
    vocab = tokenizer.get_vocab()
    for token, idx in sorted(vocab.items(), key=lambda x: x[1]):
        print(f"  {idx:2d}: '{token}'")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
