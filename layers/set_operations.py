"""
Differentiable Set Operations on volumes.

Operations:
    - Intersection: smooth_max(f_a, f_b)
    - Union: smooth_min(f_a, f_b)
    - Complement: -f_a
    - Containment: soft Monte Carlo scoring

All operations are differentiable. The containment score uses fixed-distribution
sampling with soft indicators (no rejection sampling needed).
"""

import torch
import torch.nn as nn
from config import VolumeNetConfig


def smooth_max(a: torch.Tensor, b: torch.Tensor, beta: float = 10.0) -> torch.Tensor:
    """Smooth approximation of max(a, b) via LogSumExp.

    As beta -> inf, approaches exact max.
    """
    return (1.0 / beta) * torch.logsumexp(
        torch.stack([beta * a, beta * b], dim=0), dim=0
    )


def smooth_min(a: torch.Tensor, b: torch.Tensor, beta: float = 10.0) -> torch.Tensor:
    """Smooth approximation of min(a, b)."""
    return -smooth_max(-a, -b, beta)


class SetOperations(nn.Module):
    """Differentiable set operations on implicit volumes."""

    def __init__(self, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        self.beta = cfg.beta_csg

    def intersection(
        self,
        decoder: nn.Module,
        x: torch.Tensor,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
    ) -> torch.Tensor:
        """Compute SDF of intersection: inside both A and B.

        f_intersect(x) = smooth_max(f(x,z_a), f(x,z_b))

        Args:
            decoder: ImplicitDecoder
            x: [..., n] query points
            z_a, z_b: [..., d_latent] latent codes

        Returns:
            sdf: [...] signed distance of intersection
        """
        fa = decoder(x, z_a)
        fb = decoder(x, z_b)
        return smooth_max(fa, fb, self.beta)

    def union(
        self,
        decoder: nn.Module,
        x: torch.Tensor,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
    ) -> torch.Tensor:
        """Compute SDF of union: inside A or B.

        f_union(x) = smooth_min(f(x,z_a), f(x,z_b))
        """
        fa = decoder(x, z_a)
        fb = decoder(x, z_b)
        return smooth_min(fa, fb, self.beta)

    def complement(
        self,
        decoder: nn.Module,
        x: torch.Tensor,
        z_a: torch.Tensor,
    ) -> torch.Tensor:
        """Compute SDF of complement: outside A.

        f_complement(x) = -f(x, z_a)
        """
        return -decoder(x, z_a)

    def containment_score(
        self,
        decoder: nn.Module,
        z_inner: torch.Tensor,
        z_outer: torch.Tensor,
        center_inner: torch.Tensor,
        scale_inner: torch.Tensor,
    ) -> torch.Tensor:
        """Compute soft containment score: what fraction of V_inner is inside V_outer?

        Samples from a fixed Gaussian centered at V_inner, uses soft indicators.
        Fully differentiable via reparameterization.

        Score = E_{x ~ p(inner)} [ sigma(-beta * f_outer(x)) * sigma(-beta * f_inner(x)) ]
                / E_{x ~ p(inner)} [ sigma(-beta * f_inner(x)) ]

        Args:
            decoder: ImplicitDecoder
            z_inner: [B, d_latent] inner volume latent
            z_outer: [B, d_latent] outer volume latent
            center_inner: [B, n] inner volume center
            scale_inner: [B, n] inner volume scale

        Returns:
            score: [B] containment scores in [0, 1]
        """
        B = z_inner.shape[0]
        N = self.cfg.n_containment_samples
        n = self.cfg.n_ambient
        beta = self.beta

        # Sample from fixed Gaussian around inner volume center
        # Reparameterization: x = center + scale * eps, eps ~ N(0, I)
        eps = torch.randn(B, N, n, device=z_inner.device)
        x = center_inner.unsqueeze(1) + scale_inner.unsqueeze(1) * eps  # [B, N, n]

        # Evaluate both SDFs at sample points
        f_inner = decoder(x, z_inner)  # [B, N]
        f_outer = decoder(x, z_outer)  # [B, N]

        # Soft indicators
        w_inner = torch.sigmoid(-beta * f_inner)  # [B, N] soft "inside inner"
        w_outer = torch.sigmoid(-beta * f_outer)  # [B, N] soft "inside outer"

        # Containment = fraction of inner points that are also inside outer
        numerator = (w_inner * w_outer).sum(dim=-1)   # [B]
        denominator = w_inner.sum(dim=-1) + 1e-8       # [B]

        return numerator / denominator

    def volume_measure(
        self,
        decoder: nn.Module,
        z: torch.Tensor,
        center: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        """Estimate soft volume measure via Monte Carlo.

        Args:
            decoder: ImplicitDecoder
            z: [B, d_latent]
            center: [B, n]
            scale: [B, n]

        Returns:
            measure: [B] estimated volume
        """
        B = z.shape[0]
        N = self.cfg.n_containment_samples
        n = self.cfg.n_ambient

        eps = torch.randn(B, N, n, device=z.device)
        x = center.unsqueeze(1) + scale.unsqueeze(1) * 3.0 * eps  # wider sampling

        f = decoder(x, z)
        inside = torch.sigmoid(-self.beta * f)  # [B, N]

        # Volume = fraction_inside * sampling_volume
        sampling_vol = (scale * 6.0).prod(dim=-1)  # [B] (volume of 6*scale box)
        return inside.mean(dim=-1) * sampling_vol
