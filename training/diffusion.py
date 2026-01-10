"""
Diffusion utilities for protein structure generation.

Includes:
- Cosine noise schedule
- Subspace noise (zero center-of-mass)
- Kabsch alignment for rotation-invariant loss
- SE(3) invariant loss function
"""

import torch
import torch.nn.functional as F
from torch import Tensor


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> Tensor:
    """
    Cosine noise schedule from "Improved Denoising Diffusion Probabilistic Models".

    Args:
        timesteps: Number of diffusion steps
        s: Small offset to prevent beta from being too small at t=0

    Returns:
        betas: [timesteps] tensor of noise levels
    """
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype=torch.float32) / timesteps
    alphas_cumprod = torch.cos((t + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)


class DiffusionSchedule:
    """Precomputed diffusion schedule values."""

    def __init__(self, timesteps: int = 1000, device: torch.device = None):
        self.timesteps = timesteps
        self.device = device or torch.device("cpu")

        # Compute schedule
        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        # Store on device
        self.betas = betas.to(self.device)
        self.alphas = alphas.to(self.device)
        self.alphas_cumprod = alphas_cumprod.to(self.device)
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).to(self.device)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).to(self.device)

        # For sampling
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas).to(self.device)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        self.posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.posterior_variance = self.posterior_variance.to(self.device)

    def q_sample(self, x_0: Tensor, t: Tensor, noise: Tensor = None) -> Tensor:
        """
        Forward diffusion: sample x_t given x_0.

        Args:
            x_0: Clean coordinates [B, N, 3]
            t: Timesteps [B]
            noise: Optional pre-generated noise [B, N, 3]

        Returns:
            x_t: Noisy coordinates [B, N, 3]
        """
        if noise is None:
            noise = subspace_noise(x_0)

        sqrt_alpha = self.sqrt_alphas_cumprod[t][:, None, None]  # [B, 1, 1]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t][:, None, None]

        return sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise


def subspace_noise(x: Tensor) -> Tensor:
    """
    Generate zero center-of-mass noise.

    Standard randn shifts the center of mass. We project noise to zero-CoM
    to keep all noisy samples centered at origin.

    Args:
        x: Coordinates tensor [B, N, 3] or [N, 3]

    Returns:
        noise: Zero-CoM noise with same shape as x
    """
    noise = torch.randn_like(x)
    # Subtract mean along the residue dimension
    if noise.dim() == 3:
        noise = noise - noise.mean(dim=1, keepdim=True)
    elif noise.dim() == 2:
        noise = noise - noise.mean(dim=0, keepdim=True)
    return noise


def center_coords(x: Tensor) -> Tensor:
    """
    Center coordinates at origin (translation invariance).

    Args:
        x: Coordinates [B, N, 3] or [N, 3]

    Returns:
        Centered coordinates
    """
    if x.dim() == 3:
        return x - x.mean(dim=1, keepdim=True)
    elif x.dim() == 2:
        return x - x.mean(dim=0, keepdim=True)
    return x


def kabsch_rotation(P: Tensor, Q: Tensor) -> Tensor:
    """
    Compute optimal rotation matrix to align P to Q using Kabsch algorithm.

    Finds R that minimizes ||P @ R - Q||^2

    Args:
        P: Predicted coordinates [B, N, 3] or [N, 3]
        Q: Target coordinates [B, N, 3] or [N, 3]

    Returns:
        R: Rotation matrix [B, 3, 3] or [3, 3]
    """
    batched = P.dim() == 3
    if not batched:
        P = P.unsqueeze(0)
        Q = Q.unsqueeze(0)

    B = P.shape[0]
    original_device = P.device

    # Move to CPU for SVD (MPS doesn't support SVD backward)
    P_cpu = P.detach().cpu().float()
    Q_cpu = Q.detach().cpu().float()

    # Covariance matrix: H = P^T @ Q
    H = torch.bmm(P_cpu.transpose(1, 2), Q_cpu)  # [B, 3, 3]

    # Initialize rotation matrices as identity (fallback)
    R = torch.eye(3, device="cpu").unsqueeze(0).expand(B, -1, -1).clone()

    # Process each batch element separately to handle failures
    for i in range(B):
        try:
            # SVD decomposition
            U, S, Vh = torch.linalg.svd(H[i])

            # Handle reflections (ensure proper rotation)
            d = torch.det(Vh.T @ U.T)
            sign = torch.sign(d)

            # Correct for reflection
            Vh_corrected = Vh.clone()
            Vh_corrected[2, :] *= sign

            # Rotation matrix: R = V @ U^T
            R[i] = Vh_corrected.T @ U.T
        except Exception:
            # Keep identity rotation on failure
            pass

    # Move back to original device
    R = R.to(original_device)

    if not batched:
        R = R.squeeze(0)

    return R


def kabsch_align(P: Tensor, Q: Tensor) -> Tensor:
    """
    Align P to Q using Kabsch algorithm.

    Args:
        P: Predicted coordinates [B, N, 3] or [N, 3]
        Q: Target coordinates [B, N, 3] or [N, 3]

    Returns:
        P_aligned: P rotated to best match Q
    """
    # Center both
    P_centered = center_coords(P)
    Q_centered = center_coords(Q)

    # Get optimal rotation
    R = kabsch_rotation(P_centered, Q_centered)

    # Apply rotation
    if P.dim() == 3:
        P_aligned = torch.bmm(P_centered, R)
    else:
        P_aligned = P_centered @ R

    return P_aligned


def kabsch_rmsd(P: Tensor, Q: Tensor) -> Tensor:
    """
    Compute RMSD after Kabsch alignment.

    Args:
        P: Predicted coordinates [B, N, 3]
        Q: Target coordinates [B, N, 3]

    Returns:
        rmsd: RMSD values [B]
    """
    P_aligned = kabsch_align(P, Q)
    Q_centered = center_coords(Q)

    # RMSD = sqrt(mean(||P - Q||^2))
    diff = P_aligned - Q_centered
    msd = (diff ** 2).sum(dim=-1).mean(dim=-1)  # [B]
    rmsd = torch.sqrt(msd)

    return rmsd


def invariant_loss(x_pred: Tensor, x_true: Tensor) -> Tensor:
    """
    SE(3) invariant loss: MSE after Kabsch alignment.

    Handles translation invariance by centering, and rotation invariance
    by finding the optimal alignment before computing loss.

    The rotation matrix is computed without gradients (treated as constant),
    but gradients flow through the coordinate transformation.

    Args:
        x_pred: Predicted coordinates [B, N, 3]
        x_true: Target coordinates [B, N, 3]

    Returns:
        loss: Scalar loss value
    """
    # Center both (translation invariance)
    x_pred_centered = center_coords(x_pred)
    x_true_centered = center_coords(x_true)

    # Kabsch align (rotation invariance)
    # R is computed without gradients, but applied with gradients
    with torch.no_grad():
        R = kabsch_rotation(x_pred_centered.detach(), x_true_centered.detach())

    # Apply rotation (gradients flow through x_pred_centered)
    x_pred_aligned = torch.bmm(x_pred_centered, R)

    # MSE loss
    loss = F.mse_loss(x_pred_aligned, x_true_centered)

    return loss


# DDIM sampling utilities

def ddim_sample_step(
    model_output: Tensor,
    x_t: Tensor,
    t: int,
    t_prev: int,
    schedule: DiffusionSchedule,
    eta: float = 0.0,
) -> Tensor:
    """
    Single DDIM sampling step.

    Args:
        model_output: Model's prediction of x_0
        x_t: Current noisy sample [B, N, 3]
        t: Current timestep
        t_prev: Previous timestep (closer to 0)
        schedule: Diffusion schedule
        eta: DDIM stochasticity (0 = deterministic)

    Returns:
        x_prev: Sample at t_prev
    """
    alpha_t = schedule.alphas_cumprod[t]
    alpha_prev = schedule.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0)

    # Predicted x_0
    x_0_pred = model_output

    # Direction pointing to x_t
    sigma_t = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha_t)) * torch.sqrt(1 - alpha_t / alpha_prev)

    # Coefficient for x_0
    coef_x0 = torch.sqrt(alpha_prev)

    # Coefficient for direction
    coef_dir = torch.sqrt(1 - alpha_prev - sigma_t ** 2)

    # Compute predicted noise from x_0 prediction
    eps_pred = (x_t - torch.sqrt(alpha_t) * x_0_pred) / torch.sqrt(1 - alpha_t)

    # DDIM update
    x_prev = coef_x0 * x_0_pred + coef_dir * eps_pred

    # Add noise if eta > 0
    if eta > 0 and t_prev >= 0:
        noise = subspace_noise(x_t)
        x_prev = x_prev + sigma_t * noise

    return x_prev
