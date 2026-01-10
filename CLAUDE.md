# esm.wasm

**ESM-2 protein language model in the browser via WebAssembly.**

Run Facebook's ESM-2 model entirely client-side. No backend servers, no API calls - just paste a sequence and get embeddings or masked predictions.

## Features

- **Masked Prediction** - Predict amino acids at masked positions (like BERT for proteins)
- **Embeddings** - Generate ESM-2 embeddings for protein sequences

## Quick Start

```bash
# Build WASM
wasm-pack build crates/esm_wasm --target web --out-dir ../../web/pkg

# Start server
bunx serve web -p 8080

# Open http://localhost:8080
```

## Project Structure

```
esm.wasm/
├── crates/
│   ├── esm_wasm_core/src/     # Rust ESM-2 implementation
│   │   ├── esm.rs             # ESM-2 model (embeddings, masked LM)
│   │   ├── tokenizer.rs       # Protein sequence tokenizer
│   │   └── error.rs           # Error types
│   └── esm_wasm/src/          # WASM bindings
├── scripts/
│   ├── build-wasm.sh          # Build script
│   ├── download_model.py      # Download ESM-2 weights
│   └── test_esm2.py           # Test script
├── web/
│   ├── index.html             # Web app
│   ├── models/                # Model weights (safetensors)
│   └── pkg/                   # WASM build output
```

## Development

```bash
# Build WASM
wasm-pack build crates/esm_wasm --target web --out-dir ../../web/pkg

# Run tests
cargo test -p esm_wasm_core
```

## Models

| Model | Parameters | Hidden Dim | Layers | Size |
|-------|------------|------------|--------|------|
| ESM-2 8M | 8M | 320 | 6 | ~32MB |
| ESM-2 35M | 35M | 480 | 12 | ~128MB |

The web app tries to load the 8M model first (faster), falling back to 35M.

## Technical Details

- **Candle** - Native Rust ML framework with WASM support
- **Safetensors** - Fast, safe model weight format
