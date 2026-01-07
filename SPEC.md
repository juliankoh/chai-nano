# Project Specification: Chai-1 Nano

A detailed engineering specification for building **"Chai-1 Nano"**, a distilled, single-sequence protein structure model.

This spec assumes you are an independent lab or engineer with a budget of roughly **$5k–$15k** for compute.

---

## 1. Executive Summary

* **Objective:** Create a lightweight, single-sequence protein structure model by distilling Chai-1.
* **Key Constraint:** Must run on consumer hardware (e.g., MacBook Pro / NVIDIA 4090) with <500ms latency.
* **Core Strategy:** Replace the heavy MSA processing and iterative diffusion sampling of Chai-1 with a **fixed pLM embedding** and a **one-step Consistency Model**.

---

## 2. Architecture Design

The student model will be radically simplified compared to the teacher.

### A. The Teacher (Chai-1)

* **Inputs:** MSA + Templates + pLM embeddings.
* **Trunk:** Deep Paired-Attention Transformer.
* **Head:** Iterative Diffusion Module (50–200 steps).

### B. The Student (Chai-1 Nano)

* **Inputs:** Single Sequence only.
* **Embedding Layer:** Frozen **ESM-2 (650M or 3B)**. We do not fine-tune this; we treat it as a static feature extractor to save VRAM.
* **Trunk (The "Mixer"):**
  * **Option A (Conservative):** 12-layer Transformer (PyTorch native `TransformerEncoder`).
  * **Option B (Aggressive/Fast):** A Hyena or Mamba-based mixer (linear attention) for O(L) inference on long proteins.
* **Head (The "Shot"):** A **Consistency Head** that maps the trunk features directly to XYZ coordinates in 1 step, bypassing the ODE solver.

---

## 3. Phase I: Data Factory (The "Synthetic PDB")

You cannot train on the PDB alone (~200k structures is too small). You need 1M+ diverse structures. You will generate these using the Teacher.

### Source Data

**UniRef50** (Cluster representatives). Filter for:
* Length: 50 – 512 residues (keep it short for faster training/inference initially).
* pLDDT (if available): > 70.

### Pipeline

1. **Input:** 1M sequences from UniRef50.
2. **Process:** Run Chai-1 (Teacher) in **Single Sequence Mode**.
   * *Why?* We want the Student to learn Chai-1's "pLM-only" folding capability. If we give the Teacher MSAs, the Student (who won't have MSAs) will never converge because it lacks the inputs to explain the Teacher's outputs.
3. **Output Storage:** Save `(Sequence, XYZ Coordinates, pLDDT, PAE)`.
   * Format: Compressed NumPy (`.npz`) or Safetensors. Do not use PDB text files (too slow to parse).

---

## 4. Phase II: The Distillation Protocol

We will use a composite loss function combining **Feature Matching** and **Consistency Loss**.

### Step 1: Trunk Distillation (Feature Matching)

Before training the structure head, force the Student's trunk to understand protein geometry.

* **Method:** Pass sequence S through both Teacher and Student.
* **Loss:** Minimize distance between Student's final layer and Teacher's trunk output.

```
L_feature = MSE(Proj(Student_trunk(S)), Teacher_trunk(S))
```

*(Note: You need a linear projection layer `Proj` because Student/Teacher dimensions will differ.)*

### Step 2: Head Distillation (Consistency Training)

This is the critical step to remove the diffusion loop.

* **Concept:** Instead of predicting noise ε, we predict the final structure X₀ directly from any noisy state Xₜ.
* **Technique:** **Consistency Distillation (CD)**.

1. Sample a time step t and add noise to the Teacher's predicted structure: Xₜ = X₀ + σₜ * ε.
2. Feed Xₜ (noisy structure) + Student Embeddings into the Student Head.
3. Student predicts X̂₀.
4. **Loss:** Distance between X̂₀ and X₀.

```
L_consistency = FAPE(X̂₀, X₀) + λ * MSE(X̂₀, X₀)
```

*(We add FAPE—Frame Aligned Point Error—to ensure physical plausibility, similar to AlphaFold.)*

---

## 5. Cost Breakdown & Logistics

Assumes renting GPUs from a provider like Lambda Labs or RunPod (cheaper than AWS).

### A. Compute Costs

#### 1. Data Generation (The biggest cost)

* Target: 1,000,000 sequences.
* Speed: Chai-1 on A100 takes ~5s per sequence (avg length 300).
* Total Seconds: 5M s ≈ 1,400 GPU-hours.
* Rate: ~$1.20/hr (A100 spot instance).
* **Cost:** **~$1,700**.

#### 2. Training (The Student)

* Hardware: 8x H100 (for fast iteration).
* Duration: ~4 days (100 hours).
* Rate: ~$24/hr (cluster cost).
* **Cost:** **~$2,400**.

#### 3. Validation/Burn

Extra budget for failed runs, hyperparameter tuning.
* **Budget:** **$1,500**.

**Total Estimated Compute Bill: ~$5,600.**

### B. Timeline (4 Weeks)

* **Week 1: Setup & Pipeline.** Set up Chai-1 inference. Build the "Data Factory" script. Start generating data 24/7.
* **Week 2: Student Architecture.** Code the Student model in PyTorch/Lightning. Debug shapes. Run "overfitting" tests on 100 proteins to ensure code works.
* **Week 3: Trunk Training.** Train the Student trunk on the first 50% of generated data. Monitor Feature Matching loss.
* **Week 4: Consistency Fine-tuning.** Freeze trunk, train the Head. Final evaluation on CASP14/15 targets (excluding training data).

---

## 6. Potential Pitfalls

### The "Grey Goo" Problem

Consistency models sometimes collapse into predicting the "average" protein (a globule) rather than distinct folds.

* *Fix:* Keep the λ structural loss weight high.

### VRAM Spikes

Storing 1M structures + embeddings can explode RAM.

* *Fix:* Don't pre-compute embeddings to disk (too large, ~3TB). Compute ESM embeddings *on-the-fly* during training (freeze ESM weights), or quantize them to FP8.

---

## 7. Immediate "Day 1" Tasks

1. **Rent a single A100** instance.
2. **Clone Chai-1** and verify you can run it in "Single Sequence Mode" (disable MSA search).
3. **Benchmark:** Measure exactly how many seconds it takes to fold a length-300 protein. This number decides your entire budget.
