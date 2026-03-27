"""
VolumeNet Language Model — Option A: next token prediction.

Tokens are projected into volumes, interact via sheaf diffusion,
and are decoded back to token predictions. The volumes are the
internal representation — if the framework is right, volumetric
structure should emerge because it helps prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import VolumeNetConfig
from core.implicit_decoder import ImplicitDecoder
from core.clifford_sparse import CliffordInteractionFeatures
from layers.sheaf_diffusion import SheafDiffusionBlock
from layers.set_operations import SetOperations


class VolumeEmbedding(nn.Module):
    """Project tokens into VolumeDescriptors."""

    def __init__(self, vocab_size: int, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(vocab_size, cfg.d_latent)
        self.to_center = nn.Linear(cfg.d_latent, cfg.n_ambient)
        self.to_scale = nn.Linear(cfg.d_latent, cfg.n_ambient)
        self.to_orient = nn.Linear(cfg.d_latent, cfg.n_orient_params)

        # Positional encoding
        self.pos_embed = nn.Embedding(512, cfg.d_latent)

    def forward(self, token_ids: torch.Tensor):
        """
        Args:
            token_ids: [B, L] token indices

        Returns:
            z: [B, L, d_latent]
            centers: [B, L, n]
            scales: [B, L, n]
        """
        B, L = token_ids.shape
        pos = torch.arange(L, device=token_ids.device).unsqueeze(0).expand(B, -1)

        h = self.token_embed(token_ids) + self.pos_embed(pos)  # [B, L, d_latent]
        z = h
        centers = self.to_center(h)                             # [B, L, n]
        scales = F.softplus(self.to_scale(h)) + 0.1             # [B, L, n]

        return z, centers, scales


class VolumeReadout(nn.Module):
    """Decode volume representations back to token logits."""

    def __init__(self, vocab_size: int, cfg: VolumeNetConfig):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.d_latent),
            nn.Linear(cfg.d_latent, vocab_size),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: [B, L, d_latent]
        Returns:
            logits: [B, L, vocab_size]
        """
        return self.head(z)


class CausalVolumeMask(nn.Module):
    """Apply causal masking to sheaf diffusion — only attend to past."""

    def __init__(self):
        super().__init__()

    def mask_edges(self, edge_index: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Remove edges where destination is in the future of source."""
        src, dst = edge_index[0], edge_index[1]
        # Within a sequence: src position >= dst position (can only look back)
        # Position = index % seq_len
        src_pos = src % seq_len
        dst_pos = dst % seq_len
        mask = src_pos >= dst_pos
        return edge_index[:, mask]


class VolumeNetLM(nn.Module):
    """VolumeNet Language Model for next token prediction."""

    def __init__(self, vocab_size: int, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size

        self.embedding = VolumeEmbedding(vocab_size, cfg)
        self.decoder = ImplicitDecoder(cfg)
        self.clifford = CliffordInteractionFeatures(cfg)
        self.readout = VolumeReadout(vocab_size, cfg)

        # Interaction blocks (fewer for LM to keep it fast)
        n_blocks = min(cfg.n_interaction_blocks, 2)
        self.sheaf_blocks = nn.ModuleList([
            SheafDiffusionBlock(cfg) for _ in range(n_blocks)
        ])

        self.causal_mask = CausalVolumeMask()

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: [B, L] input token indices

        Returns:
            logits: [B, L, vocab_size] next-token prediction logits
        """
        B, L = token_ids.shape

        # Embed tokens as volumes
        z, centers, scales = self.embedding(token_ids)
        # z: [B, L, d_latent], centers: [B, L, n], scales: [B, L, n]

        # Flatten batch and sequence for sheaf diffusion
        z_flat = z.reshape(B * L, -1)              # [B*L, d_latent]
        centers_flat = centers.reshape(B * L, -1)   # [B*L, n]
        scales_flat = scales.reshape(B * L, -1)     # [B*L, n]

        # Run sheaf diffusion with causal masking
        for block in self.sheaf_blocks:
            # Build graph
            edge_index = block.build_knn_graph(centers_flat, scales_flat)
            # Apply causal mask per batch element
            edge_index = self._causal_filter(edge_index, B, L)

            # Compute edge features
            edge_features = self.clifford(
                z_flat[edge_index[0]], z_flat[edge_index[1]],
                centers_flat[edge_index[0]], centers_flat[edge_index[1]],
                scales_flat[edge_index[0]], scales_flat[edge_index[1]],
            )

            # Diffusion
            for step in block.diffusion_steps:
                z_flat = step(z_flat, edge_index, edge_features)

            # Residual from stalk projection
            z_flat = z.reshape(B * L, -1) + block.from_stalk(block.to_stalk(z_flat))

        # Reshape back
        z_out = z_flat.reshape(B, L, -1)

        # Predict next token
        logits = self.readout(z_out)
        return logits

    def _causal_filter(self, edge_index: torch.Tensor, B: int, L: int) -> torch.Tensor:
        """Filter edges to enforce causality: only look at past positions."""
        src, dst = edge_index[0], edge_index[1]

        # Batch index and position within sequence
        src_batch = src // L
        dst_batch = dst // L
        src_pos = src % L
        dst_pos = dst % L

        # Keep edges only within same batch AND source can see destination (dst <= src)
        mask = (src_batch == dst_batch) & (dst_pos <= src_pos)
        return edge_index[:, mask]

    def loss(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Compute next-token prediction loss.

        Args:
            token_ids: [B, L] input tokens

        Returns:
            cross-entropy loss
        """
        logits = self.forward(token_ids[:, :-1])   # [B, L-1, vocab]
        targets = token_ids[:, 1:]                   # [B, L-1]
        return F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            targets.reshape(-1),
        )
