# NanoFold Development Status

## Project Overview
Client-side protein structure prediction using Rust, WebAssembly, and diffusion models.

## Current Status: Milestone 1 Complete (Verified)

### Completed
- [x] **Rust project structure** - Cargo workspace with `nanofold_core` and `nanofold_web` crates
- [x] **ESM-2 tokenizer** - Amino acid sequence tokenization (33 token vocab, verified against HuggingFace)
- [x] **ESM-2 model in Candle** - Full transformer with pre-LN architecture, rotary embeddings
- [x] **Inference verification** - Output matches HuggingFace within <1% mean, <2% std deviation
- [x] **WASM bindings** - `wasm-bindgen` interface exposing `load_model`, `embed`, `tokenize`
- [x] **Web demo** - Vanilla HTML/JS frontend at `web/index.html`
- [x] **Model download script** - `uv run scripts/download_model.py` fetches ESM-2 8M from HuggingFace
- [x] **Integration tests** - `cargo test -p nanofold_core` verifies tokenizer and model output

### In Progress
- [ ] **Milestone 2: EGNN Diffusion Head** - PyTorch training pipeline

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
│   ├── nanofold_core/src/
│   │   ├── lib.rs          # Public API
│   │   ├── esm.rs          # ESM-2 transformer
│   │   ├── tokenizer.rs    # AA tokenizer
│   │   └── error.rs        # Error types
│   └── nanofold_web/src/
│       └── lib.rs          # WASM bindings
├── web/
│   ├── index.html          # Demo UI
│   ├── pkg/                # WASM output
│   └── models/             # Safetensors files
├── scripts/
│   ├── build-wasm.sh
│   └── download_model.py
├── SPEC.md                 # Full specification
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
Start Milestone 2: Create PyTorch training script for EGNN diffusion head.
