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
Download ESM-2 model and convert to safetensors format.

Usage:
    uv run scripts/download_model.py          # Download 8M model (default)
    uv run scripts/download_model.py --small  # Download 8M model
    uv run scripts/download_model.py --medium # Download 35M model
    uv run scripts/download_model.py --both   # Download both models
"""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import EsmForMaskedLM, EsmTokenizer


MODELS = {
    "small": {
        "name": "facebook/esm2_t6_8M_UR50D",
        "filename": "esm2_t6_8M_UR50D.safetensors",
        "hidden_size": 320,
    },
    "medium": {
        "name": "facebook/esm2_t12_35M_UR50D",
        "filename": "esm2_t12_35M_UR50D.safetensors",
        "hidden_size": 480,
    },
}


def download_model(model_key: str, output_dir: Path) -> Path:
    """Download and convert a single ESM-2 model to safetensors."""
    model_info = MODELS[model_key]
    model_name = model_info["name"]
    output_path = output_dir / model_info["filename"]

    if output_path.exists():
        print(f"Model already exists: {output_path}")
        return output_path

    print(f"Downloading {model_name}...")
    model = EsmForMaskedLM.from_pretrained(model_name)
    tokenizer = EsmTokenizer.from_pretrained(model_name)

    print("Model config:")
    print(f"  Hidden size: {model.config.hidden_size}")
    print(f"  Num layers: {model.config.num_hidden_layers}")
    print(f"  Num attention heads: {model.config.num_attention_heads}")
    print(f"  Vocab size: {model.config.vocab_size}")

    # Get state dict and clone tensors (some may share memory)
    state_dict = model.state_dict()
    renamed_dict = {key: value.clone() for key, value in state_dict.items()}

    print(f"Saving to {output_path}...")
    save_file(renamed_dict, output_path)

    file_size = output_path.stat().st_size / (1024 * 1024)
    print(f"Model saved! Size: {file_size:.2f} MB")

    # Quick test
    _test_model(model, tokenizer)

    return output_path


def _test_model(model, tokenizer):
    """Run a quick masked prediction test."""
    print("\n=== Testing masked prediction ===")
    sequence = "MKT<mask>Y"
    inputs = tokenizer(sequence, return_tensors="pt")
    print(f"Input: {sequence}")
    print(f"Token IDs: {inputs['input_ids'][0].tolist()}")

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    mask_idx = (inputs["input_ids"] == tokenizer.mask_token_id).nonzero()[0, 1].item()
    mask_logits = logits[0, mask_idx]
    probs = torch.softmax(mask_logits, dim=-1)
    top5 = torch.topk(probs, 5)

    print(f"Mask position: {mask_idx}")
    print("Top 5 predictions:")
    for prob, idx in zip(top5.values, top5.indices):
        token = tokenizer.decode([idx.item()])
        print(f"  {token}: {prob.item():.4f}")


def main():
    parser = argparse.ArgumentParser(description="Download ESM-2 models")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--small", action="store_true", help="Download 8M model (default)"
    )
    group.add_argument("--medium", action="store_true", help="Download 35M model")
    group.add_argument("--both", action="store_true", help="Download both models")
    args = parser.parse_args()

    output_dir = Path(__file__).parent.parent / "web" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.both:
        models_to_download = ["small", "medium"]
    elif args.medium:
        models_to_download = ["medium"]
    else:
        models_to_download = ["small"]

    for model_key in models_to_download:
        print(f"\n{'='*50}")
        print(f"Downloading {model_key} model...")
        print(f"{'='*50}\n")
        download_model(model_key, output_dir)

    print("\nDone!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
