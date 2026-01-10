# Milestone 2 Spec: EGNN Diffusion Head Training ("MiniRF")

## Overview

Train a lightweight EGNN-based diffusion model that takes ESM-2 embeddings and generates 3D Cα coordinates for protein backbones. Designed for browser deployment.

**Input:** ESM-2 embeddings `[seq_len, 480]` + noisy coordinates + timestep
**Output:** Denoised coordinates `[seq_len, 3]`

---

## Current Progress (Last Updated: Jan 9, 2025)

### Status: Ready for Full Training

**Completed:**
- Data pipeline: 2,337 proteins processed with ESM-2 35M embeddings (408 MB)
- Model: 1.5M parameter EGNN with proper weight initialization
- Sanity check: Overfit-one test passed (loss → 0)

**Next Steps:**
```bash
# Resume full training
uv run scripts/train_minirf.py --epochs 100

# Or test overfit-10 first
uv run scripts/train_minirf.py --overfit-n 10 --epochs 200
```

**Known Issues Fixed:**
- MPS SVD backward not supported → Kabsch computed on CPU with no_grad
- Model outputting huge values → Output layers initialized to near-zero
- Missing `packaging` dependency → Added to script

**Checkpoints saved to:** `checkpoints/`

---

## Checklist

### Phase 1: Data Pipeline
- [x] Download CATH dataset (`chain_set.jsonl`)
- [x] Write `download_cath.py` script
- [x] Write `process_cath.py` script
  - [x] Filter sequences (40 ≤ length ≤ 128)
  - [x] Extract Cα coordinates
  - [x] Center and scale coordinates (÷10)
  - [x] Generate train/val/test splits
- [x] Cache ESM-2 35M embeddings for all sequences
- [x] Verify data pipeline outputs correct shapes

### Phase 2: Model Implementation
- [x] Implement `training/diffusion.py`
  - [x] Cosine noise schedule
  - [x] Subspace noise (zero-CoM)
  - [x] Kabsch alignment function
  - [x] Invariant loss function
- [x] Implement `training/egnn.py`
  - [x] Sinusoidal time embedding
  - [x] Relative positional encoding
  - [x] EGNN layer (message passing + coord update)
  - [x] Full EGNNDiffusion model
- [x] Implement `training/dataset.py`
  - [x] PyTorch Dataset class
  - [x] Collate function for variable-length sequences

### Phase 3: Training
- [x] Write `train_minirf.py` script
  - [x] Training loop with Kabsch-MSE loss
  - [x] Validation loop with RMSD metric
  - [x] Checkpointing
  - [ ] Logging (wandb optional)
- [x] Sanity check: overfit 1 protein (loss → 0)
- [ ] Sanity check: overfit 10 proteins
- [ ] Full training on CATH dataset
- [ ] Validation RMSD < 5Å

### Phase 4: Export & Integration
- [ ] Export trained model to safetensors
- [ ] Verify file size < 15MB
- [ ] Implement DDIM sampling (50 steps)
- [ ] Test inference produces valid coordinates

---

## 1. Data Pipeline

### Source

**Ingraham CATH Dataset** (`chain_set.jsonl`)

- **URL:** `https://people.csail.mit.edu/ingraham/graph-protein-design/data/cath/`
- **Format:** JSON Lines with fields: `seq`, `coords`, `name`, `CATH`, etc.

**Why CATH over raw PDB:**
1. Already cleaned, parsed, and validated ("MNIST of protein geometry")
2. No PDB parsing hell (missing residues, alternate locations, insertion codes)
3. Topology-based train/val/test splits prevent data leakage from homologous proteins
4. Simple JSON format — load entire dataset in 5 lines of Python

### Filtering Criteria

- **Length:** 40 ≤ `len(seq)` ≤ 128
- **Split:** Use existing `train`, `validation`, `test` splits from dataset

### Preprocessing & Normalization

1. **Extract:** Cα coordinates only from nested coordinate lists → `[seq_len, 3]`
2. **Center:** `x = x - x.mean(dim=0)` (translate to origin)
3. **Scale:** `x = x / 10.0`

**Why scale?** Raw PDB coordinates range 0-50Å. Neural networks struggle with high variance. Scaling to ~N(0,1) range stabilizes diffusion training. **Remember to multiply by 10 at inference time.**

### ESM Embedding Cache

- **Model:** `esm2_t12_35M_UR50D` (35M params, 480-dim embeddings)
- **Why 35M?** The 650M/3B models are too large for browser. Training on 35M embeddings ensures the model learns to fold with "weaker" signals realistic for deployment.
- **Storage:** Pre-compute and save as `.npy` files per protein

### File Structure

```
data/
├── chain_set.jsonl           # Raw CATH dataset
├── processed/
│   ├── metadata.parquet      # name, seq, split, length
│   ├── coords/
│   │   ├── 1a0a.npy          # [seq_len, 3] scaled coords
│   │   └── ...
│   └── embeddings/
│       ├── 1a0a.npy          # [seq_len, 480]
│       └── ...
├── splits/
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
```

---

## 2. Model Architecture

### Inputs

| Tensor | Shape | Description |
|--------|-------|-------------|
| `h` | `[N, 480]` | ESM-2 35M embeddings |
| `x_t` | `[N, 3]` | Noisy coordinates |
| `t` | scalar | Diffusion timestep |

### Output

| Tensor | Shape | Description |
|--------|-------|-------------|
| `x_0` | `[N, 3]` | Predicted clean coordinates |

### Architecture Overview

```python
class EGNNDiffusion(nn.Module):
    def __init__(self):
        self.time_embed = SinusoidalEmbedding(dim=64)
        self.input_proj = Linear(480 + 64, 128)  # ESM + time
        self.seq_pos_embed = Embedding(256, 32)  # relative position
        self.egnn_layers = nn.ModuleList([
            EGNNLayer(node_dim=128, edge_dim=32) for _ in range(4)
        ])
        self.output_proj = Linear(128, 3)
```

### EGNN Layer (with Relative Positional Encoding)

Standard EGNN fails to see chain connectivity. We add **sequence distance encoding**.

```python
class EGNNLayer(nn.Module):
    def forward(self, h, x, seq_pos):
        # 1. Edge Features
        d_ij = ||x_i - x_j||^2                    # spatial distance (invariant)
        seq_dist = self.pos_embed(|i - j|)       # sequence distance (CRITICAL)
        edge_attr = MLP([h_i, h_j, d_ij, seq_dist])

        # 2. Coordinate Update (Equivariant)
        coord_weight = MLP(edge_attr)            # scalar per edge
        x_new = x + sum_j((x_i - x_j) * coord_weight)

        # 3. Node Update
        m_i = sum_j(edge_attr)                   # aggregate messages
        h_new = h + MLP([h, m_i])

        return h_new, x_new
```

### Graph Construction

- **Fully Connected:** Max length 128 → 128² = 16K edges per protein
- Simple and stable (avoids k-NN gradient issues)
- Fast enough for training

### Parameter Budget

- Target: ~2-5M parameters
- Export size: < 15MB safetensors

---

## 3. Diffusion Formulation

### Noise Schedule

- **Type:** Cosine schedule
- **Timesteps:** T = 1000 (training), 50 (inference with DDIM)

### Subspace Diffusion (Zero Center-of-Mass)

Standard `randn` shifts the center of mass. We must project noise to zero-CoM:

```python
noise = torch.randn_like(x)
noise = noise - noise.mean(dim=1, keepdim=True)  # CRITICAL
```

This keeps all noisy samples centered at origin.

### Forward Process

```
q(x_t | x_0) = N(x_t; √ᾱ_t * x_0, (1-ᾱ_t) * I)
```

With zero-CoM noise applied.

### Prediction Target

**Predict x₀ (clean coordinates)** — not ε (noise).

Predicting noise in 3D structures is unstable because small rotation errors accumulate. Predicting final geometry directly is more robust.

---

## 4. Loss Function: Kabsch-MSE

We must handle SE(3) invariance explicitly.

```python
def invariant_loss(x_pred, x_true):
    # 1. Translation Invariance: Remove CoM
    x_pred = x_pred - x_pred.mean(dim=1, keepdim=True)
    x_true = x_true - x_true.mean(dim=1, keepdim=True)

    # 2. Rotation Invariance: Kabsch alignment
    R = kabsch_rotation(x_pred, x_true)  # optimal rotation matrix
    x_pred_aligned = x_pred @ R

    # 3. MSE on aligned coordinates
    return F.mse_loss(x_pred_aligned, x_true)
```

**Why Kabsch?** The model can predict the correct fold in any orientation. Kabsch finds the optimal rotation before computing loss, so the model isn't penalized for arbitrary rotations.

---

## 5. Training Details

### Hyperparameters

```python
batch_size = 64
lr = 1e-4
optimizer = AdamW(weight_decay=0.01)
scheduler = CosineAnnealingLR(T_max=100_epochs)
gradient_clip = 1.0
timesteps = 1000
coord_scale = 10.0  # divide coords by this during preprocessing
```

### Training Loop

```python
for batch in dataloader:
    h = batch['embeddings']      # [B, N, 480]
    x_0 = batch['coords']        # [B, N, 3] (pre-scaled by /10)

    # Sample timestep
    t = torch.randint(0, T, (B,))

    # Forward diffusion with zero-CoM noise
    noise = torch.randn_like(x_0)
    noise = noise - noise.mean(dim=1, keepdim=True)
    x_t = sqrt_alpha_bar[t] * x_0 + sqrt_one_minus_alpha_bar[t] * noise

    # Predict clean coordinates
    x_pred = model(h, x_t, t)

    # Kabsch-aligned loss
    loss = invariant_loss(x_pred, x_0)

    loss.backward()
    clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
```

### Sanity Checks

| Check | Pass Condition |
|-------|----------------|
| Overfit 1 protein | Loss → ~0, generated sample matches ground truth |
| Overfit 10 proteins | Loss → ~0, can reconstruct all 10 |
| Validation RMSD | Track Cα RMSD on held-out set (remember to scale back ×10) |

---

## 6. Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Cα RMSD** | After Kabsch alignment, root-mean-square deviation (in Ångströms) |
| **GDT-TS** | Global Distance Test (% of Cα within 1/2/4/8Å) |
| **TM-score** | Template Modeling score (0-1, >0.5 = same fold) |

### Targets

- Overfit 1 protein: RMSD < 0.5Å
- Validation (unseen): RMSD < 5Å average is a good start

**Note:** Compute metrics on unscaled coordinates (multiply predictions by 10).

---

## 7. Inference (Sampling)

### DDPM Sampling

```python
x_T = torch.randn(seq_len, 3)
x_T = x_T - x_T.mean(dim=0)  # zero CoM

for t in reversed(range(T)):
    x_pred = model(h, x_t, t)
    # Reverse diffusion step...
    x_t = ...

# Scale back to Ångströms
x_final = x_t * 10.0
```

### DDIM Acceleration

- Reduce 1000 steps → 50 steps
- Essential for browser inference (<2 sec target)

---

## 8. Export to Safetensors

```python
from safetensors.torch import save_file

state_dict = model.state_dict()
save_file(state_dict, "diffusion_head.safetensors")

# Verify size
import os
size_mb = os.path.getsize("diffusion_head.safetensors") / 1e6
assert size_mb < 15, f"Model too large: {size_mb:.1f}MB"
```

---

## 9. File Deliverables

```
data/
    chain_set.jsonl           # CATH dataset (download once)

scripts/
    download_cath.py          # uv run scripts/download_cath.py
    process_cath.py           # uv run scripts/process_cath.py
    train_minirf.py           # uv run scripts/train_minirf.py

training/
    egnn.py                   # EGNN with relative positional encoding
    diffusion.py              # Noise schedule, subspace sampling, Kabsch loss
    dataset.py                # PyTorch Dataset for CATH
```

**Note:** Model code lives in `training/` (not `models/`) to avoid confusion with the `web/models/` directory containing safetensors weights.

---

## 10. Implementation Order

1. **Data Setup**
   ```bash
   uv run scripts/download_cath.py      # Fetch chain_set.jsonl
   uv run scripts/process_cath.py       # Filter + cache ESM-2 35M embeddings
   ```

2. **Sanity Check**
   ```bash
   uv run scripts/train_minirf.py --overfit-one    # Train on 1 protein
   ```
   - Use subspace noise + Kabsch loss
   - Pass: loss → 0, generated sample matches ground truth

3. **Full Training**
   ```bash
   uv run scripts/train_minirf.py                  # Train on full CATH
   ```
   - Validate using RMSD (scaled back ×10)

4. **Browser Export**
   - Export to safetensors
   - Verify size < 15MB

---

## 11. Dependencies (uv inline scripts)

All Python scripts use `uv` with PEP 723 inline metadata. No `requirements.txt` or `pyproject.toml` needed.

**Example script header:**
```python
#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch>=2.0",
#     "transformers",
#     "safetensors",
#     "pandas",
#     "pyarrow",
#     "einops",
#     "wandb",
# ]
# ///
```

**Running scripts:**
```bash
uv run scripts/download_cath.py
uv run scripts/process_cath.py
uv run scripts/train_minirf.py
```

**Core dependencies by script:**

| Script | Dependencies |
|--------|--------------|
| `download_cath.py` | `requests` |
| `process_cath.py` | `torch`, `transformers`, `safetensors`, `pandas`, `pyarrow` |
| `train_minirf.py` | `torch`, `safetensors`, `einops`, `wandb` (optional) |

---

## 12. Key Differences from Original Spec

| Aspect | Original | Updated |
|--------|----------|---------|
| Dataset | Raw PDB | Ingraham CATH |
| ESM Model | 8M (320-dim) | 35M (480-dim) |
| Coord preprocessing | Center only | Center + scale ÷10 |
| EGNN | Basic | + Relative positional encoding |
| Noise | Standard randn | Zero-CoM subspace |
| Loss | MSE | Kabsch-aligned MSE |

---

## 13. Open Questions

| Question | Current Decision |
|----------|------------------|
| Coordinate representation | Cα only |
| Graph connectivity | Fully connected |
| Diffusion target | Predict x₀ |
| Number of EGNN layers | 4 |
| Hidden dimension | 128 |
