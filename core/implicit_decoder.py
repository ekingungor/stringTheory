"""
Shared Implicit Decoder — the volume shape engine.

Maps (point, latent_code) -> signed distance value.
The zero-level-set of this function defines the volume boundary.
V = { x in R^n : f(x, z) <= 0 }
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import VolumeNetConfig


class RandomFourierFeatures(nn.Module):
    """Fixed random Fourier features for positional encoding.

    gamma(x) = [sin(Bx), cos(Bx)]  where B ~ N(0, sigma^2 I)

    Provides frequency control independent of ambient dimension n.
    Not learned — fixed at initialization.
    """

    def __init__(self, cfg: VolumeNetConfig):
        super().__init__()
        B = torch.randn(cfg.d_freq, cfg.n_ambient) * cfg.freq_sigma
        self.register_buffer('B', B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [..., n_ambient]
        Returns:
            gamma: [..., 2 * d_freq]
        """
        proj = x @ self.B.T  # [..., d_freq]
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class ImplicitDecoder(nn.Module):
    """Shared MLP decoder: f(x, z) -> signed distance.

    Architecture:
        Input: [RFF(x); z]
        MLP with skip connection at midpoint
        Output: scalar signed distance

    Shared across all volumes — the latent code z selects the shape.
    """

    def __init__(self, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        self.rff = RandomFourierFeatures(cfg)

        input_dim = cfg.decoder_input_dim  # 2*d_freq + d_latent
        w = cfg.decoder_width
        skip_at = cfg.decoder_skip_at

        # Build layers
        layers_before_skip = []
        layers_after_skip = []

        # First layer
        layers_before_skip.append(nn.Linear(input_dim, w))
        layers_before_skip.append(nn.LayerNorm(w))
        layers_before_skip.append(nn.SiLU())

        # Layers before skip
        for i in range(1, skip_at):
            layers_before_skip.append(nn.Linear(w, w))
            layers_before_skip.append(nn.LayerNorm(w))
            layers_before_skip.append(nn.SiLU())

        self.pre_skip = nn.Sequential(*layers_before_skip)

        # Skip connection projection
        self.skip_proj = nn.Linear(input_dim + w, w)

        # Layers after skip
        for i in range(skip_at, cfg.decoder_depth - 1):
            layers_after_skip.append(nn.Linear(w, w))
            layers_after_skip.append(nn.LayerNorm(w))
            layers_after_skip.append(nn.SiLU())

        self.post_skip = nn.Sequential(*layers_after_skip)

        # Final output layer
        self.output = nn.Linear(w, 1)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Compute signed distance for points x given latent code z.

        Args:
            x: [..., n_ambient] points in LOCAL frame (already transformed)
            z: [..., d_latent] latent codes (broadcast-compatible with x)

        Returns:
            sdf: [...] signed distance values
        """
        gamma = self.rff(x)  # [..., 2*d_freq]

        # Expand z to match x's batch dims if needed
        if z.dim() < gamma.dim():
            # z: [B, d_latent], gamma: [B, N, 2*d_freq]
            z = z.unsqueeze(-2).expand(*gamma.shape[:-1], z.shape[-1])

        inp = torch.cat([gamma, z], dim=-1)  # [..., decoder_input_dim]

        h = self.pre_skip(inp)               # [..., w]
        h = self.skip_proj(torch.cat([inp, h], dim=-1))  # [..., w]
        h = F.silu(h)
        h = self.post_skip(h)                # [..., w]
        sdf = self.output(h).squeeze(-1)     # [...]

        return sdf

    def gradient(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Compute spatial gradient grad_x f(x, z).

        Used for:
        - Eikonal regularization (||grad|| = 1)
        - Boundary point projection
        - Implicit function theorem (dx*/dz)

        Args:
            x: [..., n_ambient] points (requires_grad must be True)
            z: [..., d_latent] latent codes

        Returns:
            grad: [..., n_ambient] spatial gradient
        """
        x = x.detach().requires_grad_(True)
        sdf = self.forward(x, z)
        grad = torch.autograd.grad(
            sdf.sum(), x, create_graph=True
        )[0]
        return grad

    def eikonal_loss(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Eikonal regularization: (||grad_x f|| - 1)^2.

        Ensures f is a valid signed distance function.
        """
        grad = self.gradient(x, z)
        return ((grad.norm(dim=-1) - 1.0) ** 2).mean()
