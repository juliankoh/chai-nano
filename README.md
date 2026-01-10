# esm.wasm

**https://esmwasm.pages.dev/**

ESM-2 protein language model in the browser via WebAssembly.

Run Facebook's ESM-2 model entirely client-side. Rewrote the ESM-2 inference pipeline code in Rust, then compiled to WASM to be run performantly in the browser. 

## Features

- **Masked Prediction** - Predict amino acids at masked positions (like BERT for proteins)
- **Embeddings** - Generate ESM-2 embeddings for protein sequences

## Quick Start

```bash
# Build WASM
wasm-pack build crates/esm_wasm --target web --out-dir ../../web/pkg

# Install dependencies
cd web && npm install

# Start dev server
npm run dev
```

## Project Structure

```
esm.wasm/
├── crates/
│   ├── esm_wasm_core/     # Rust ESM-2 implementation
│   │   ├── esm.rs         # ESM-2 model (embeddings, masked LM)
│   │   ├── tokenizer.rs   # Protein sequence tokenizer
│   │   └── error.rs       # Error types
│   └── esm_wasm/          # WASM bindings
├── scripts/
│   ├── download_model.py  # Download ESM-2 weights
│   └── test_esm2.py       # Test script
└── web/                   # React frontend
    ├── src/
    ├── public/models/     # Model weights (safetensors)
    └── pkg/               # WASM build output
```

## Development

```bash
# Build WASM
wasm-pack build crates/esm_wasm --target web --out-dir ../../web/pkg

# Run Rust tests
cargo test -p esm_wasm_core

# Build web app for production
cd web && npm run build
```

## Models

| Model | Parameters | Hidden Dim | Layers | Size |
|-------|------------|------------|--------|------|
| ESM-2 8M | 8M | 320 | 6 | ~32MB |
| ESM-2 35M | 35M | 480 | 12 | ~128MB |

The web app loads the 8M model by default.

## Technical Details

- **Candle** - Native Rust ML framework with WASM support
- **Safetensors** - Fast, safe model weight format
- **Vite + React** - Modern frontend tooling
