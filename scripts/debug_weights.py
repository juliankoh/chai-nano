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
Debug script to print weight values for comparison with Rust.
"""

from pathlib import Path

import torch
from safetensors import safe_open
from transformers import EsmModel, EsmTokenizer


def main():
    model_name = "facebook/esm2_t6_8M_UR50D"
    model_path = Path(__file__).parent.parent / "web" / "models" / "esm2_t6_8M_UR50D.safetensors"

    print("Loading HuggingFace model...")
    hf_model = EsmModel.from_pretrained(model_name)
    hf_model.eval()
    tokenizer = EsmTokenizer.from_pretrained(model_name)

    # Print embedding weights (first 5x5)
    print("\n=== HuggingFace Embedding Weights (first 5x5) ===")
    hf_embed = hf_model.embeddings.word_embeddings.weight.data
    print(hf_embed[:5, :5])

    # Load our safetensors file
    print("\n=== Safetensors Embedding Weights (first 5x5) ===")
    with safe_open(model_path, framework="pt") as f:
        st_embed = f.get_tensor("esm.embeddings.word_embeddings.weight")
        print(st_embed[:5, :5])

    # Test simple embedding lookup
    print("\n=== Embedding lookup for 'M' (token 20) ===")
    print(f"HF: {hf_embed[20, :10]}")
    print(f"ST: {st_embed[20, :10]}")

    # Test forward pass just through embeddings
    print("\n=== Forward pass through embeddings only ===")
    sequence = "MKTAY"
    inputs = tokenizer(sequence, return_tensors="pt", add_special_tokens=True)
    print(f"Token IDs: {inputs['input_ids'][0].tolist()}")

    with torch.no_grad():
        # Get embeddings only (before any transformer layers)
        input_embeds = hf_model.embeddings.word_embeddings(inputs["input_ids"])
        print(f"Embedding shape: {input_embeds.shape}")
        print(f"First token embedding (first 10): {input_embeds[0, 0, :10]}")
        print(f"Embedding mean: {input_embeds.mean():.6f}")
        print(f"Embedding std: {input_embeds.std():.6f}")

    # Print layer norm weights
    print("\n=== Layer 0 Attention LayerNorm weights ===")
    ln_weight = hf_model.encoder.layer[0].attention.LayerNorm.weight.data
    ln_bias = hf_model.encoder.layer[0].attention.LayerNorm.bias.data
    print(f"Weight (first 10): {ln_weight[:10]}")
    print(f"Bias (first 10): {ln_bias[:10]}")

    # List all weight names in safetensors
    print("\n=== All keys in safetensors file ===")
    with safe_open(model_path, framework="pt") as f:
        for key in sorted(f.keys())[:30]:
            tensor = f.get_tensor(key)
            print(f"  {key}: {tensor.shape}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
