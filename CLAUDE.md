# esm.wasm

**https://esmwasm.pages.dev/**

ESM-2 protein language model in the browser via WebAssembly.

Run Facebook's ESM-2 model entirely client-side. No backend servers, no API calls - just paste a sequence and get embeddings or masked predictions.

## Features

- **Masked Prediction** - Predict amino acids at masked positions (like BERT for proteins)
- **Embeddings** - Generate ESM-2 embeddings for protein sequences

## Quick Start

```bash
# Build WASM
wasm-pack build crates/esm_wasm --target web --out-dir ../../web/pkg

# Start dev server
cd web && bun dev

# Open http://localhost:5173
```

Model weights are fetched live from HuggingFace.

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
│   └── build-wasm.sh          # Build script
├── web/
│   ├── src/                   # React app (Vite + TypeScript)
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

The model is fetched directly from HuggingFace on first load.

## Technical Details

- **Candle** - Native Rust ML framework with WASM support
- **Safetensors** - Fast, safe model weight format
