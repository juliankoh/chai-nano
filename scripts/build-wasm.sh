#!/bin/bash
set -e

# Build the WASM package
echo "Building esm.wasm..."
wasm-pack build crates/esm_wasm --target web --out-dir ../../web/pkg

echo "Build complete! Files are in web/pkg/"
echo ""
echo "To run the demo:"
echo "  cd web && bun dev"
echo ""
echo "Model weights are fetched live from HuggingFace."
