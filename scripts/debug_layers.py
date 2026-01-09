#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "transformers",
# ]
# ///
"""
Debug ESM-2 layer by layer to understand the architecture.
"""

import torch
from transformers import EsmModel, EsmTokenizer


def main():
    model_name = "facebook/esm2_t6_8M_UR50D"

    print("Loading model...")
    model = EsmModel.from_pretrained(model_name)
    model.eval()
    tokenizer = EsmTokenizer.from_pretrained(model_name)

    sequence = "MKTAY"
    inputs = tokenizer(sequence, return_tensors="pt", add_special_tokens=True)
    print(f"Token IDs: {inputs['input_ids'][0].tolist()}")

    with torch.no_grad():
        # Step 1: Embedding lookup
        hidden_states = model.embeddings.word_embeddings(inputs["input_ids"])
        print(f"\n=== After embedding lookup ===")
        print(f"Shape: {hidden_states.shape}")
        print(f"First token first 10: {hidden_states[0, 0, :10]}")
        print(f"Mean: {hidden_states.mean():.6f}, Std: {hidden_states.std():.6f}")

        # Step 2: Through layer 0
        layer0 = model.encoder.layer[0]

        # Look at the layer structure
        print(f"\n=== Layer 0 structure ===")
        print(f"Layer 0 modules: {list(layer0._modules.keys())}")
        print(f"Attention modules: {list(layer0.attention._modules.keys())}")
        print(f"Attention self modules: {list(layer0.attention.self._modules.keys())}")

        # What does the forward pass look like?
        # From HuggingFace source, ESM uses:
        # 1. attention.self (query, key, value projections + attention)
        # 2. attention.output (dense projection)
        # 3. attention.LayerNorm (after attention)
        # 4. intermediate.dense (FFN first layer)
        # 5. output.dense (FFN second layer)
        # 6. LayerNorm (after FFN)

        # Let's trace manually
        print(f"\n=== Manual layer 0 trace ===")

        # Attention self
        attn_self = layer0.attention.self
        query = attn_self.query(hidden_states)
        key = attn_self.key(hidden_states)
        value = attn_self.value(hidden_states)
        print(f"Query shape: {query.shape}")
        print(f"Query first 10: {query[0, 0, :10]}")

        # Check if there's rotary embedding applied
        print(f"\nRotary embedding inv_freq: {attn_self.rotary_embeddings.inv_freq}")

        # The attention mechanism
        # ESM2 uses rotary embeddings, so Q and K are rotated before attention
        # Let me check how HuggingFace applies rotary

        # Full forward through layer 0
        layer0_out = layer0(hidden_states)[0]
        print(f"\n=== After layer 0 ===")
        print(f"Shape: {layer0_out.shape}")
        print(f"First token first 10: {layer0_out[0, :10]}")
        print(f"Mean: {layer0_out.mean():.6f}, Std: {layer0_out.std():.6f}")

        # Trace through attention manually to understand the flow
        print(f"\n=== Attention internals ===")

        # The attention.self computes Q, K, V and does the attention
        # The attention.output projects back
        # The attention.LayerNorm is applied... when?

        # Let's check by looking at output shapes
        attn_output = layer0.attention(hidden_states)
        print(f"Attention output: {type(attn_output)}")
        if isinstance(attn_output, tuple):
            print(f"  [0] shape: {attn_output[0].shape}")
            print(f"  [0] first 10: {attn_output[0][0, :10]}")
        else:
            print(f"  shape: {attn_output.shape}")

        # Reset hidden_states for full forward pass
        hidden_states = model.embeddings.word_embeddings(inputs["input_ids"])

        # After all layers + final layer norm
        for i, layer in enumerate(model.encoder.layer):
            hidden_states = layer(hidden_states)[0]

        hidden_states = model.encoder.emb_layer_norm_after(hidden_states)
        print(f"\n=== After all layers + final LayerNorm ===")
        print(f"Shape: {hidden_states.shape}")
        print(f"First token first 10: {hidden_states[0, :10]}")
        print(f"Mean: {hidden_states.mean():.6f}, Std: {hidden_states.std():.6f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
