"""
Sheaf Diffusion Layer — relational message passing with edge-specific maps.

Unlike standard GNN attention (single scalar affinity per pair), sheaf
diffusion gives each edge its own linear restriction map. This naturally
encodes asymmetric relations (containment is not symmetric) and avoids
oversmoothing.

The sheaf Laplacian diffusion update:
    delta_i = sum_{j in N(i)} F_{i<-ij}^T (F_{i<-ij} z_i - F_{j<-ij} z_j)
    z_i = z_i - alpha * delta_i + MLP(z_i, delta_i)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import VolumeNetConfig


class SheafDiffusionLayer(nn.Module):
    """One step of sheaf Laplacian diffusion over a volume graph."""

    def __init__(self, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_stalk

        # Edge-conditioned restriction maps: phi_ij -> two linear maps
        self.left_map = nn.Sequential(
            nn.Linear(cfg.d_interact, d * d),
        )
        self.right_map = nn.Sequential(
            nn.Linear(cfg.d_interact, d * d),
        )

        # Residual update MLP
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Learned step size — start very small to prevent oversmoothing
        self.alpha = nn.Parameter(torch.tensor(0.01))

    def forward(
        self,
        z: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        """One sheaf diffusion step.

        Args:
            z: [N, d_stalk] node features (volume latent codes projected to stalk dim)
            edge_index: [2, E] edge indices
            edge_features: [E, d_interact] Clifford interaction features per edge

        Returns:
            z_new: [N, d_stalk] updated node features
        """
        N, d = z.shape
        E = edge_index.shape[1]

        # Compute restriction maps for each edge
        F_left = self.left_map(edge_features).reshape(E, d, d)    # [E, d, d]
        F_right = self.right_map(edge_features).reshape(E, d, d)  # [E, d, d]

        src, dst = edge_index[0], edge_index[1]  # [E]

        # Compute sheaf Laplacian contribution per edge
        z_src = z[src]  # [E, d]
        z_dst = z[dst]  # [E, d]

        # F_left @ z_src - F_right @ z_dst
        diff = torch.einsum('eij,ej->ei', F_left, z_src) - \
               torch.einsum('eij,ej->ei', F_right, z_dst)  # [E, d]

        # F_left^T @ diff (contribution to src node)
        contrib = torch.einsum('eji,ej->ei', F_left, diff)  # [E, d]

        # Scatter-add contributions to source nodes
        delta = torch.zeros_like(z)
        delta.scatter_add_(0, src.unsqueeze(1).expand(-1, d), contrib)

        # Update: residual + MLP
        z_new = z - self.alpha * delta + self.update_mlp(torch.cat([z, delta], dim=-1))

        return z_new


class SheafDiffusionBlock(nn.Module):
    """Multiple steps of sheaf diffusion with graph construction."""

    def __init__(self, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg

        # Project from volume latent to stalk space
        self.to_stalk = nn.Linear(cfg.d_latent, cfg.d_stalk)
        self.from_stalk = nn.Linear(cfg.d_stalk, cfg.d_latent)

        # T_sheaf diffusion layers (weight-shared or independent)
        self.diffusion_steps = nn.ModuleList([
            SheafDiffusionLayer(cfg) for _ in range(cfg.t_sheaf)
        ])

    def build_knn_graph(self, centers: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        """Build k-nearest-neighbor graph based on scaled distance.

        Args:
            centers: [N, n] volume centers
            scales: [N, n] volume scales

        Returns:
            edge_index: [2, E] bidirectional edges
        """
        N = centers.shape[0]
        K = min(self.cfg.k_neighbors, N - 1)

        # Pairwise scaled distance
        diff = centers.unsqueeze(0) - centers.unsqueeze(1)  # [N, N, n]
        avg_scale = (scales.unsqueeze(0) + scales.unsqueeze(1)) / 2  # [N, N, n]
        scaled_dist = (diff / avg_scale).norm(dim=-1)  # [N, N]

        # Set self-distance to infinity
        scaled_dist.fill_diagonal_(float('inf'))

        # Top-K nearest
        _, knn_idx = scaled_dist.topk(K, dim=-1, largest=False)  # [N, K]

        # Build edge_index
        src = torch.arange(N, device=centers.device).unsqueeze(1).expand(-1, K).reshape(-1)
        dst = knn_idx.reshape(-1)
        edge_index = torch.stack([src, dst], dim=0)  # [2, N*K]

        return edge_index

    def forward(
        self,
        z: torch.Tensor,
        centers: torch.Tensor,
        scales: torch.Tensor,
        edge_features_fn=None,
    ) -> torch.Tensor:
        """Run sheaf diffusion block.

        Args:
            z: [N, d_latent] volume latent codes
            centers: [N, n] volume centers
            scales: [N, n] volume scales
            edge_features_fn: callable(src_idx, dst_idx) -> [E, d_interact]

        Returns:
            z_updated: [N, d_latent]
        """
        edge_index = self.build_knn_graph(centers, scales)

        # Compute edge features via Clifford interaction
        if edge_features_fn is not None:
            edge_features = edge_features_fn(edge_index[0], edge_index[1])
        else:
            # Fallback: use raw distance features
            E = edge_index.shape[1]
            edge_features = torch.zeros(E, self.cfg.d_interact, device=z.device)

        # Project to stalk space
        h = self.to_stalk(z)

        # Diffusion steps
        for step in self.diffusion_steps:
            h = step(h, edge_index, edge_features)

        # Project back and residual
        z_updated = z + self.from_stalk(h)

        return z_updated
