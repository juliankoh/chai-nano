# NanoFold Development Status

## Project Overview
Client-side protein structure prediction using Rust, WebAssembly, and diffusion models.

## Current Status: Milestone 2 In Progress

### Milestone 1: Complete ✓
- [x] Rust project structure, ESM-2 tokenizer, ESM-2 model in Candle
- [x] WASM bindings, Web demo, Integration tests

### Milestone 2: EGNN Diffusion Head (In Progress)
- [x] **Data pipeline** - CATH dataset (2,337 proteins), ESM-2 35M embeddings cached
- [x] **Model architecture** - 1.5M param EGNN with relative positional encoding
- [x] **Training infrastructure** - Kabsch-MSE loss, checkpointing, validation
- [x] **Sanity check** - Overfit-one test passed (loss → 0)
- [ ] **Full training** - Ready to run
- [ ] **Export** - Safetensors for browser

### Not Started
- [ ] **Milestone 3: Port EGNN to Rust** - Translate trained model to Candle
- [ ] **Milestone 4: Full Product** - 3D visualization with Mol*

## Quick Start

```bash
# Build WASM
wasm-pack build crates/nanofold_web --target web --out-dir ../../web/pkg

# Download ESM-2 model (~29MB)
uv run scripts/download_model.py

# Start dev server
python3 -m http.server 8080 -d web

# Open http://localhost:8080
```

## Architecture

```
Input: "MKTAY..."  (amino acid sequence)
         │
         ▼
   ┌─────────────┐
   │ ESM-2 8M    │  ← Frozen backbone (29MB safetensors)
   │ Tokenizer   │
   └─────────────┘
         │
         ▼
   [seq_len, 320]   (embeddings)
         │
         ▼
   ┌─────────────┐
   │ EGNN Head   │  ← To be trained (Milestone 2)
   │ (Diffusion) │
   └─────────────┘
         │
         ▼
   [seq_len, 3]     (x, y, z coordinates)
```

## File Structure

```
nanofold/
├── crates/
│   ├── nanofold_core/src/  # Rust inference engine
│   └── nanofold_web/src/   # WASM bindings
├── training/               # PyTorch training code (Milestone 2)
│   ├── diffusion.py        # Noise schedule, Kabsch loss
│   ├── egnn.py             # EGNN architecture
│   └── dataset.py          # CATH dataset loader
├── scripts/
│   ├── download_model.py   # ESM-2 8M/35M download
│   ├── download_cath.py    # CATH dataset download
│   ├── process_cath.py     # Preprocess + cache embeddings
│   └── train_minirf.py     # Training script
├── data/                   # Training data (gitignored)
│   ├── chain_set.jsonl     # Raw CATH dataset
│   └── processed/          # Coords + embeddings
├── checkpoints/            # Training checkpoints (gitignored)
├── web/                    # Browser demo
├── SPEC.md                 # Full specification
├── TRAIN_SPEC.md           # Milestone 2 training spec
└── CLAUDE.md               # This file
```

## Key Decisions
- **Candle over ONNX** - Native Rust, better WASM support
- **ESM-2 8M over 35M** - Smaller download, sufficient for short sequences
- **Vanilla JS frontend** - Simple for now, can add React later
- **uv for Python** - Fast dependency resolution for training scripts

## Testing

```bash
# Run all tests
cargo test -p nanofold_core

# Generate Python reference outputs
uv run scripts/test_esm2.py

# Debug layer-by-layer comparison
uv run scripts/debug_layers.py
```

## Known Issues
- WebGPU not yet enabled (using CPU backend)
- Rotary embeddings pre-computed at max sequence length (1026)
- Minor numerical differences vs HuggingFace (<0.05 per element) due to float precision

## Next Action
Run full training for Milestone 2:
```bash
uv run scripts/train_minirf.py --epochs 100
```
See `TRAIN_SPEC.md` for detailed progress and specs.
