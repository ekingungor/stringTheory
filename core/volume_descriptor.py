"""
VolumeDescriptor — the fundamental data type of VolumeNet.

Each concept is represented as a volume in ambient space R^n,
parameterized by a latent code, position, scale, and orientation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import VolumeNetConfig


def skew_symmetric(params: torch.Tensor, n: int) -> torch.Tensor:
    """Convert a flat vector of n*(n-1)/2 params into an n x n skew-symmetric matrix."""
    batch = params.shape[:-1]
    A = torch.zeros(*batch, n, n, device=params.device, dtype=params.dtype)
    idx = torch.triu_indices(n, n, offset=1)
    A[..., idx[0], idx[1]] = params
    A = A - A.transpose(-2, -1)
    return A


def cayley_map(A: torch.Tensor) -> torch.Tensor:
    """Cayley map: skew-symmetric A -> rotation matrix R = (I - A)(I + A)^{-1}.

    Differentiable, unconstrained parameterization of SO(n).
    """
    n = A.shape[-1]
    I = torch.eye(n, device=A.device, dtype=A.dtype).expand_as(A)
    return torch.linalg.solve(I + A, I - A)


def to_local_batched(x, center, scale, orient_params, n_ambient):
    """Transform points to local canonical frame (batched, standalone).

    x_local = diag(1/scale) @ R^T @ (x - center)

    Args:
        x: [B, N, n] points in ambient space
        center: [B, n]
        scale: [B, n]
        orient_params: [B, n_orient_params]
        n_ambient: int

    Returns:
        x_local: [B, N, n]
    """
    # Center
    x_centered = x - center.unsqueeze(1)  # [B, N, n]

    # Rotate (R^T @ x = x @ R for orthogonal R)
    A = skew_symmetric(orient_params, n_ambient)  # [B, n, n]
    R = cayley_map(A)  # [B, n, n]
    x_rotated = torch.einsum('bni,bji->bnj', x_centered, R)  # [B, N, n]

    # Scale
    x_scaled = x_rotated / scale.unsqueeze(1)  # [B, N, n]
    return x_scaled


class VolumeDescriptor(nn.Module):
    """Learnable volume descriptor for a single concept.

    Represents a volume in R^n via:
        z:        latent code -> parameterizes shape via shared decoder
        center:   position in ambient space
        scale:    anisotropic scale (positive, via softplus)
        orient:   rotation (SO(n) via Cayley map of skew-symmetric matrix)
        topo_sig: target Betti numbers (positive, via softplus)
    """

    def __init__(self, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        self.z = nn.Parameter(torch.randn(cfg.d_latent) * 0.01)
        self.center = nn.Parameter(torch.randn(cfg.n_ambient) * 0.1)
        self._scale = nn.Parameter(torch.zeros(cfg.n_ambient))  # softplus -> positive
        self._orient = nn.Parameter(torch.zeros(cfg.n_orient_params) * 0.01)
        self._topo_sig = nn.Parameter(torch.zeros(cfg.k_betti))

    @property
    def scale(self) -> torch.Tensor:
        return F.softplus(self._scale) + 0.1  # minimum scale to avoid collapse

    @property
    def rotation(self) -> torch.Tensor:
        A = skew_symmetric(self._orient, self.cfg.n_ambient)
        return cayley_map(A)

    @property
    def topo_sig(self) -> torch.Tensor:
        return F.softplus(self._topo_sig)

    def to_local(self, x: torch.Tensor) -> torch.Tensor:
        """Transform points from ambient space to local canonical frame.

        Args:
            x: [..., n_ambient] points in ambient space

        Returns:
            x_local: [..., n_ambient] points in local frame
        """
        x_centered = x - self.center
        R = self.rotation  # [n, n]
        x_rotated = x_centered @ R  # R^T @ x = x @ R (since R orthogonal)
        x_scaled = x_rotated / self.scale
        return x_scaled

    def to_ambient(self, x_local: torch.Tensor) -> torch.Tensor:
        """Transform points from local frame back to ambient space."""
        x_scaled = x_local * self.scale
        R = self.rotation
        x_rotated = x_scaled @ R.T
        return x_rotated + self.center


class VolumeBank(nn.Module):
    """A bank of learnable VolumeDescriptors, one per concept.

    For Option B training: each concept in the vocabulary gets its own
    volume descriptor, learned via relationship supervision.
    """

    def __init__(self, n_concepts: int, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        self.n_concepts = n_concepts

        # Batched parameters for all concepts
        self.z = nn.Parameter(torch.randn(n_concepts, cfg.d_latent) * 0.01)
        self.center = nn.Parameter(torch.randn(n_concepts, cfg.n_ambient) * 0.1)
        self._scale = nn.Parameter(torch.zeros(n_concepts, cfg.n_ambient))
        self._orient = nn.Parameter(torch.zeros(n_concepts, cfg.n_orient_params) * 0.01)
        self._topo_sig = nn.Parameter(torch.zeros(n_concepts, cfg.k_betti))

    def scale(self, idx: torch.Tensor = None) -> torch.Tensor:
        s = self._scale if idx is None else self._scale[idx]
        return F.softplus(s) + 0.1

    def rotation(self, idx: torch.Tensor = None) -> torch.Tensor:
        orient = self._orient if idx is None else self._orient[idx]
        A = skew_symmetric(orient, self.cfg.n_ambient)
        return cayley_map(A)

    def topo_sig(self, idx: torch.Tensor = None) -> torch.Tensor:
        t = self._topo_sig if idx is None else self._topo_sig[idx]
        return F.softplus(t)

    def get_latent(self, idx: torch.Tensor) -> torch.Tensor:
        return self.z[idx]

    def get_center(self, idx: torch.Tensor) -> torch.Tensor:
        return self.center[idx]

    def to_local(self, idx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Transform points to local frame of concept at idx.

        Args:
            idx: [B] concept indices
            x: [B, N, n_ambient] points in ambient space

        Returns:
            x_local: [B, N, n_ambient]
        """
        c = self.center[idx]           # [B, n]
        s = self.scale(idx)            # [B, n]
        R = self.rotation(idx)         # [B, n, n]

        x_centered = x - c.unsqueeze(1)              # [B, N, n]
        x_rotated = torch.einsum('bni,bji->bnj', x_centered, R)  # [B, N, n]
        x_scaled = x_rotated / s.unsqueeze(1)         # [B, N, n]
        return x_scaled
