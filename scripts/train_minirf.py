#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "numpy",
#     "tqdm",
#     "safetensors",
#     "packaging",
# ]
# ///
"""
Train the MiniRF EGNN diffusion model for protein structure prediction.

Usage:
    uv run scripts/train_minirf.py                     # Full training
    uv run scripts/train_minirf.py --overfit-one       # Overfit single protein (sanity check)
    uv run scripts/train_minirf.py --overfit-n 10      # Overfit N proteins
    uv run scripts/train_minirf.py --epochs 50         # Custom epochs
    uv run scripts/train_minirf.py --device cuda       # Use GPU
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from training.diffusion import DiffusionSchedule, subspace_noise, invariant_loss, kabsch_rmsd
from training.egnn import EGNNDiffusion, count_parameters
from training.dataset import get_dataloader

COORD_SCALE = 10.0  # Remember to multiply outputs by this at inference


def train_epoch(
    model: nn.Module,
    dataloader,
    optimizer,
    schedule: DiffusionSchedule,
    device: torch.device,
    epoch: int,
) -> dict:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch in pbar:
        coords = batch["coords"].to(device)  # [B, N, 3]
        embeddings = batch["embeddings"].to(device)  # [B, N, 480]
        mask = batch["mask"].to(device)  # [B, N]

        B = coords.shape[0]

        # Sample random timesteps
        t = torch.randint(0, schedule.timesteps, (B,), device=device)

        # Forward diffusion with zero-CoM noise
        noise = subspace_noise(coords)
        x_t = schedule.q_sample(coords, t, noise)

        # Predict clean coordinates
        optimizer.zero_grad()
        x_pred = model(embeddings, x_t, t)

        # Check for NaN/inf in predictions
        if not torch.isfinite(x_pred).all():
            print(f"Warning: NaN/inf in predictions, skipping batch")
            continue

        # Compute loss only on valid (non-padded) positions
        # We need to handle the mask properly for Kabsch alignment
        loss = compute_masked_loss(x_pred, coords, mask)

        # Skip if loss is invalid or extremely large
        if not torch.isfinite(loss) or loss.item() > 100.0:
            print(f"Warning: Invalid loss ({loss.item():.2e}), skipping batch")
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * B
        total_samples += B

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return {"loss": total_loss / max(total_samples, 1)}


def compute_masked_loss(x_pred: torch.Tensor, x_true: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Compute invariant loss with masking for padded sequences.

    For simplicity, we compute loss per sample and average.
    """
    B = x_pred.shape[0]
    losses = []

    for i in range(B):
        valid = mask[i]  # [N]
        pred_i = x_pred[i, valid]  # [L, 3]
        true_i = x_true[i, valid]  # [L, 3]

        # Add batch dim for invariant_loss
        loss_i = invariant_loss(pred_i.unsqueeze(0), true_i.unsqueeze(0))

        # Skip invalid or extremely large losses
        if torch.isfinite(loss_i) and loss_i.item() < 100.0:
            losses.append(loss_i)

    if len(losses) == 0:
        # Return a small default loss if all are invalid
        return torch.tensor(0.0, device=x_pred.device, requires_grad=True)

    return torch.stack(losses).mean()


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader,
    schedule: DiffusionSchedule,
    device: torch.device,
) -> dict:
    """Validate and compute RMSD metrics."""
    model.eval()
    total_loss = 0.0
    total_rmsd = 0.0
    total_samples = 0

    for batch in dataloader:
        coords = batch["coords"].to(device)
        embeddings = batch["embeddings"].to(device)
        mask = batch["mask"].to(device)

        B = coords.shape[0]

        # Use t=0 for validation (predict from slightly noisy input)
        t = torch.zeros(B, dtype=torch.long, device=device)
        noise = subspace_noise(coords)
        x_t = schedule.q_sample(coords, t, noise)

        x_pred = model(embeddings, x_t, t)

        # Compute loss and RMSD per sample
        for i in range(B):
            valid = mask[i]
            pred_i = x_pred[i, valid].unsqueeze(0)
            true_i = coords[i, valid].unsqueeze(0)

            loss_i = invariant_loss(pred_i, true_i)
            rmsd_i = kabsch_rmsd(pred_i, true_i) * COORD_SCALE  # Scale back to Angstroms

            total_loss += loss_i.item()
            total_rmsd += rmsd_i.item()
            total_samples += 1

    return {
        "val_loss": total_loss / total_samples,
        "val_rmsd": total_rmsd / total_samples,
    }


def save_checkpoint(
    model: nn.Module,
    optimizer,
    scheduler,
    epoch: int,
    metrics: dict,
    path: Path,
):
    """Save training checkpoint."""
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "metrics": metrics,
    }, path)


def export_safetensors(model: nn.Module, path: Path):
    """Export model weights to safetensors format."""
    from safetensors.torch import save_file
    save_file(model.state_dict(), path)
    size_mb = path.stat().st_size / 1e6
    print(f"Exported to {path} ({size_mb:.2f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Train MiniRF diffusion model")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/mps/cpu)")
    parser.add_argument("--overfit-one", action="store_true", help="Overfit single protein")
    parser.add_argument("--overfit-n", type=int, default=None, help="Overfit N proteins")
    parser.add_argument("--timesteps", type=int, default=1000, help="Diffusion timesteps")
    parser.add_argument("--save-every", type=int, default=10, help="Save checkpoint every N epochs")
    parser.add_argument("--data-dir", type=str, default="data/processed", help="Data directory")
    parser.add_argument("--output-dir", type=str, default="checkpoints", help="Output directory")
    args = parser.parse_args()

    # Device selection
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine sample limits for overfitting modes
    max_samples = None
    if args.overfit_one:
        max_samples = 1
        args.epochs = max(args.epochs, 500)  # Need more epochs for single sample
        print("Mode: Overfit single protein")
    elif args.overfit_n:
        max_samples = args.overfit_n
        print(f"Mode: Overfit {max_samples} proteins")
    else:
        print("Mode: Full training")

    # Create dataloaders
    train_loader = get_dataloader(
        args.data_dir,
        split="train",
        batch_size=args.batch_size if not args.overfit_one else 1,
        shuffle=True,
        max_samples=max_samples,
    )

    val_loader = get_dataloader(
        args.data_dir,
        split="validation",
        batch_size=args.batch_size,
        shuffle=False,
        max_samples=max_samples if max_samples else None,
    )

    # Create model
    model = EGNNDiffusion(
        esm_dim=480,
        node_dim=128,
        edge_dim=32,
        hidden_dim=256,
        time_dim=64,
        num_layers=4,
        max_seq_len=128,
    ).to(device)

    print(f"Model parameters: {count_parameters(model):,}")

    # Create diffusion schedule
    schedule = DiffusionSchedule(timesteps=args.timesteps, device=device)

    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    best_val_rmsd = float("inf")
    history = []

    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print()

    for epoch in range(1, args.epochs + 1):
        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, schedule, device, epoch)

        # Validate
        val_metrics = validate(model, val_loader, schedule, device)

        # Update scheduler
        scheduler.step()

        # Combine metrics
        metrics = {**train_metrics, **val_metrics, "epoch": epoch, "lr": scheduler.get_last_lr()[0]}
        history.append(metrics)

        # Print progress
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Loss: {metrics['loss']:.4f} | "
            f"Val Loss: {metrics['val_loss']:.4f} | "
            f"Val RMSD: {metrics['val_rmsd']:.2f}Å | "
            f"LR: {metrics['lr']:.2e}"
        )

        # Save best model
        if val_metrics["val_rmsd"] < best_val_rmsd:
            best_val_rmsd = val_metrics["val_rmsd"]
            save_checkpoint(model, optimizer, scheduler, epoch, metrics, output_dir / "best.pt")
            print(f"  -> New best RMSD: {best_val_rmsd:.2f}Å")

        # Periodic checkpoint
        if epoch % args.save_every == 0:
            save_checkpoint(model, optimizer, scheduler, epoch, metrics, output_dir / f"epoch_{epoch}.pt")

    # Save final model
    save_checkpoint(model, optimizer, scheduler, args.epochs, metrics, output_dir / "final.pt")

    # Export to safetensors
    export_safetensors(model, output_dir / "diffusion_head.safetensors")

    # Save training history
    with open(output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete!")
    print(f"Best validation RMSD: {best_val_rmsd:.2f}Å")
    print(f"Checkpoints saved to: {output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
