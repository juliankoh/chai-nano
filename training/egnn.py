"""
EGNN (Equivariant Graph Neural Network) for protein structure diffusion.

Features:
- SE(3) equivariant coordinate updates
- Relative positional encoding for chain connectivity
- Sinusoidal time embedding
- Fully connected graph for sequences up to 128 residues
"""

import math

import torch
import torch.nn as nn
from torch import Tensor


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional embedding for diffusion timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: Tensor) -> Tensor:
        """
        Args:
            t: Timesteps [B] (integer or float)

        Returns:
            emb: Time embeddings [B, dim]
        """
        device = t.device
        half_dim = self.dim // 2
        emb_scale = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb_scale)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class RelativePositionEmbedding(nn.Module):
    """Learnable embedding for relative sequence positions."""

    def __init__(self, max_dist: int = 128, dim: int = 32):
        super().__init__()
        # Embed distances from -max_dist to +max_dist
        self.max_dist = max_dist
        self.embedding = nn.Embedding(2 * max_dist + 1, dim)

    def forward(self, seq_len: int, device: torch.device) -> Tensor:
        """
        Generate relative position embeddings for all pairs.

        Args:
            seq_len: Sequence length N
            device: Device to create tensor on

        Returns:
            rel_pos: Relative position embeddings [N, N, dim]
        """
        # Create position indices
        pos = torch.arange(seq_len, device=device)
        # Compute pairwise distances: i - j
        rel_pos = pos[:, None] - pos[None, :]  # [N, N]
        # Clamp to [-max_dist, max_dist] and shift to [0, 2*max_dist]
        rel_pos = torch.clamp(rel_pos, -self.max_dist, self.max_dist) + self.max_dist
        # Embed
        return self.embedding(rel_pos)  # [N, N, dim]


class EGNNLayer(nn.Module):
    """
    Single EGNN layer with message passing and equivariant coordinate updates.

    Key properties:
    - Node features updated via aggregated messages (invariant)
    - Coordinates updated via weighted sum of displacement vectors (equivariant)
    """

    def __init__(
        self,
        node_dim: int = 128,
        edge_dim: int = 32,
        hidden_dim: int = 256,
        act: nn.Module = nn.SiLU(),
    ):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim

        # Edge MLP: computes messages from node pairs + distance + relative position
        # Input: h_i, h_j, ||x_i - x_j||^2, rel_pos_embedding
        edge_input_dim = 2 * node_dim + 1 + edge_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            act,
            nn.Linear(hidden_dim, hidden_dim),
            act,
        )

        # Coordinate update MLP: scalar weight for displacement vectors
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            act,
            nn.Linear(hidden_dim, 1),
        )

        # Node update MLP
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            act,
            nn.Linear(hidden_dim, node_dim),
        )

    def forward(
        self,
        h: Tensor,
        x: Tensor,
        rel_pos_emb: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            h: Node features [B, N, node_dim]
            x: Coordinates [B, N, 3]
            rel_pos_emb: Relative position embeddings [N, N, edge_dim]

        Returns:
            h_new: Updated node features [B, N, node_dim]
            x_new: Updated coordinates [B, N, 3]
        """
        B, N, _ = h.shape

        # Compute pairwise squared distances (invariant)
        # x_i - x_j: [B, N, N, 3]
        x_diff = x[:, :, None, :] - x[:, None, :, :]  # [B, N, N, 3]
        dist_sq = (x_diff ** 2).sum(dim=-1, keepdim=True)  # [B, N, N, 1]

        # Concatenate node features for all pairs
        h_i = h[:, :, None, :].expand(-1, -1, N, -1)  # [B, N, N, node_dim]
        h_j = h[:, None, :, :].expand(-1, N, -1, -1)  # [B, N, N, node_dim]

        # Expand relative position embedding for batch
        rel_pos = rel_pos_emb[None, :, :, :].expand(B, -1, -1, -1)  # [B, N, N, edge_dim]

        # Edge features
        edge_input = torch.cat([h_i, h_j, dist_sq, rel_pos], dim=-1)  # [B, N, N, 2*node_dim + 1 + edge_dim]
        edge_features = self.edge_mlp(edge_input)  # [B, N, N, hidden_dim]

        # Coordinate update (equivariant)
        # Weight for each displacement vector
        coord_weights = self.coord_mlp(edge_features)  # [B, N, N, 1]
        # Weighted sum of displacements: sum_j (x_i - x_j) * w_ij
        # Note: we use x_i - x_j (pointing from j to i) and sum over j
        coord_update = (x_diff * coord_weights).sum(dim=2)  # [B, N, 3]
        x_new = x + coord_update

        # Node update
        # Aggregate messages: sum over j
        msg_agg = edge_features.sum(dim=2)  # [B, N, hidden_dim]
        node_input = torch.cat([h, msg_agg], dim=-1)  # [B, N, node_dim + hidden_dim]
        h_new = h + self.node_mlp(node_input)  # Residual connection

        return h_new, x_new


class EGNNDiffusion(nn.Module):
    """
    Full EGNN diffusion model for protein structure prediction.

    Takes ESM-2 embeddings + noisy coordinates + timestep
    and predicts clean coordinates.
    """

    def __init__(
        self,
        esm_dim: int = 480,
        node_dim: int = 128,
        edge_dim: int = 32,
        hidden_dim: int = 256,
        time_dim: int = 64,
        num_layers: int = 4,
        max_seq_len: int = 128,
    ):
        super().__init__()

        self.esm_dim = esm_dim
        self.node_dim = node_dim
        self.num_layers = num_layers

        # Time embedding
        self.time_embed = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim),
        )

        # Input projection: ESM embedding + time -> node features
        self.input_proj = nn.Linear(esm_dim + time_dim, node_dim)

        # Relative position embedding
        self.rel_pos_embed = RelativePositionEmbedding(max_dist=max_seq_len, dim=edge_dim)

        # EGNN layers
        self.layers = nn.ModuleList([
            EGNNLayer(
                node_dim=node_dim,
                edge_dim=edge_dim,
                hidden_dim=hidden_dim,
            )
            for _ in range(num_layers)
        ])

        # Output projection: node features -> coordinate update
        self.output_proj = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )

        # Initialize output layer to near-zero so initial predictions ≈ input
        self._init_weights()

    def _init_weights(self):
        """Initialize weights for stable training."""
        # Initialize output projection to near-zero
        # This makes initial predictions close to the noisy input
        nn.init.zeros_(self.output_proj[-1].weight)
        nn.init.zeros_(self.output_proj[-1].bias)

        # Initialize EGNN coord update MLPs to small values
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.coord_mlp[-1].weight, gain=0.01)
            nn.init.zeros_(layer.coord_mlp[-1].bias)

    def forward(
        self,
        esm_embeddings: Tensor,
        x_t: Tensor,
        t: Tensor,
    ) -> Tensor:
        """
        Forward pass: predict clean coordinates from noisy input.

        Args:
            esm_embeddings: ESM-2 embeddings [B, N, esm_dim]
            x_t: Noisy coordinates [B, N, 3]
            t: Timesteps [B]

        Returns:
            x_0_pred: Predicted clean coordinates [B, N, 3]
        """
        B, N, _ = esm_embeddings.shape

        # Time embedding
        t_emb = self.time_embed(t)  # [B, time_dim]
        t_emb = self.time_mlp(t_emb)  # [B, time_dim]

        # Expand time embedding to all residues
        t_emb = t_emb[:, None, :].expand(-1, N, -1)  # [B, N, time_dim]

        # Concatenate ESM + time and project to node features
        h = torch.cat([esm_embeddings, t_emb], dim=-1)  # [B, N, esm_dim + time_dim]
        h = self.input_proj(h)  # [B, N, node_dim]

        # Get relative position embeddings
        rel_pos_emb = self.rel_pos_embed(N, x_t.device)  # [N, N, edge_dim]

        # Initial coordinates
        x = x_t

        # EGNN layers
        for layer in self.layers:
            h, x = layer(h, x, rel_pos_emb)

        # Final coordinate prediction (as offset from noisy input)
        x_offset = self.output_proj(h)  # [B, N, 3]
        x_0_pred = x + x_offset

        return x_0_pred


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick test
    model = EGNNDiffusion(
        esm_dim=480,
        node_dim=128,
        edge_dim=32,
        hidden_dim=256,
        num_layers=4,
    )

    print(f"Model parameters: {count_parameters(model):,}")

    # Test forward pass
    B, N = 2, 64
    esm = torch.randn(B, N, 480)
    x_t = torch.randn(B, N, 3)
    t = torch.randint(0, 1000, (B,))

    x_0_pred = model(esm, x_t, t)
    print(f"Input shape: {x_t.shape}")
    print(f"Output shape: {x_0_pred.shape}")
