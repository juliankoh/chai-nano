# Project Spec: NanoFold

## 1. High-Level Objective

Build a web application that takes an amino acid sequence and generates a 3D protein structure entirely in the browser (Client-Side).

- **Constraint:** No backend inference servers.
- **Constraint:** Total download size < 50MB.
- **Goal:** Learn Rust, Systems Engineering, and modern ML deployment (WASM/WebGPU).

## 2. The Machine Learning Architecture

To satisfy the size constraint, we use a **Backbone + Head** architecture with quantization.

### The Backbone (Feature Extractor)

- **Model:** `facebook/esm2_t6_8M_UR50D` (8M params) or `esm2_t12_35M_UR50D` (35M params).
- **Role:** Converts amino acid sequences into rich embedding vectors.
- **Optimization:** Quantized to **Int8** or **Q4_0** (4-bit) to reduce size by 4x-8x.

### The Head (Structure Generator)

- **Model:** A lightweight **EGNN (Equivariant Graph Neural Network)** Diffusion Decoder.
- **Role:** Takes embeddings + random noise → iteratively denoises to 3D coordinates.
- **Constraint:** Trained strictly on short sequences (< 128 residues) to maximize accuracy-per-parameter.

## 3. Tech Stack

| Component | Technology | Role |
| --- | --- | --- |
| **Training (Offline)** | **Python, PyTorch** | Training the EGNN head, exporting weights to SafeTensors. |
| **Inference Engine** | **Rust, Candle** | Loading models, running forward passes. |
| **Compute Backend** | **WASM + WebGPU** | Executing Rust code in browser, accessing GPU for speed. |
| **Frontend UI** | **React / TS** | Input handling, UI state (or Rust frameworks like Yew/Dioxus). |
| **Visualization** | **Mol* / wgpu** | Rendering the final PDB file or the diffusion trajectory. |

## 4. Component Implementation Details

### Phase A: The Offline Trainer (Python)

- **Data Source:** PDB, filtered for single chains, length 40-128 amino acids.
- **Pipeline:**
  1. Pass sequence through frozen ESM-2 → Get Embeddings.
  2. Add noise to ground-truth coordinates (forward diffusion).
  3. Train custom EGNN to predict noise (reverse diffusion) conditioned on Embeddings.

- **Deliverable:** `diffusion_head.safetensors` (trained weights).

### Phase B: The Rust Inference Engine (`crate: nanofold_core`)

This is the core library compiled to WASM.

- **Dependencies:** `candle-core`, `candle-nn`, `wasm-bindgen`.
- **Key Structs:**
  - `EsmBackbone`: Loads quantized ESM weights, runs embedding pass.
  - `DiffusionHead`: Implements the EGNN math in pure Rust/Candle.
  - `Scheduler`: Manages the noise schedule (e.g., DDPM or cosine schedule).

- **Public API:**
  ```rust
  fn load_models(backbone_bytes: &[u8], head_bytes: &[u8]) -> Result<Runner>;
  fn fold(sequence: String, steps: usize) -> Result<Vec<AtomCoords>>;
  ```

### Phase C: The Web Client

- **Assets:**
  - `esm2_quantized.safetensors` (~10-20MB).
  - `diffusion_head.safetensors` (~2-5MB).

- **Workflow:**
  1. User visits site → JS fetches `.safetensors` files (cached after first visit).
  2. JS passes buffers to WASM.
  3. User types "MKTAY..." and hits "Fold".
  4. WASM runs loop (approx 2-5 seconds on WebGPU).
  5. WASM returns PDB string.
  6. Frontend renders structure.

## 5. Roadmap

### Milestone 1: The "Hello World" (Feasibility)

- Set up a Rust WASM project with `candle`.
- Load the standard quantized ESM-2 model in the browser.
- Input text → Output embedding vector to console.
- *Success Criteria:* It runs without crashing and uses WebGPU.

### Milestone 2: The Training (ML)

- Write the PyTorch training script.
- Train the EGNN head on a small dataset (e.g., 5000 small proteins).
- Verify it can overfit/memorize a single protein structure.

### Milestone 3: The "Port" (Systems)

- Translate the EGNN PyTorch code layer-by-layer into Rust using `candle`.
- Verify that Rust output matches PyTorch output exactly (within float error).

### Milestone 4: The Product

- Connect the UI.
- Add a visualization canvas.

## 6. Risk Management

- **Risk:** `candle` doesn't support a specific PyTorch operation in WASM yet.
  - *Mitigation:* Stick to standard ops (MatMul, ReLU, LayerNorm, Softmax). Avoid complex custom kernels.

- **Risk:** Browser runs out of memory.
  - *Mitigation:* Use the 8M parameter ESM-2 model instead of 35M if needed.

- **Risk:** Inference is too slow.
  - *Mitigation:* Reduce diffusion steps (e.g., use DDIM to cut steps from 1000 to 50).
