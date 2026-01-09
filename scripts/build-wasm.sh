#!/bin/bash
set -e

# Build the WASM package
echo "Building WASM package..."
wasm-pack build crates/nanofold_web --target web --out-dir ../../web/pkg

echo "Build complete! Files are in web/pkg/"
echo ""
echo "To run the demo:"
echo "  1. Download ESM-2 model: python scripts/download_model.py"
echo "  2. Start a server: python -m http.server 8080 -d web"
echo "  3. Open http://localhost:8080"
