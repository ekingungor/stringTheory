"""
Sparse Clifford Algebra — geometric algebra without exponential cost.

Instead of materializing the full 2^n Clifford algebra, we store blades
as wedge products of vectors and compute products via vector-level formulas.

Key operations:
    - Blade construction from vectors
    - Geometric product of two blades
    - Grade decomposition
    - Inner and outer products
"""

import torch
import torch.nn as nn
from config import VolumeNetConfig


def _gram_schmidt(vectors: torch.Tensor) -> torch.Tensor:
    """Batched Gram-Schmidt orthonormalization. MPS-compatible (no QR).

    Args:
        vectors: [B, k, n] — k vectors to orthonormalize

    Returns:
        ortho: [B, k, n] — orthonormal vectors
    """
    B, k, n = vectors.shape
    ortho = []
    for i in range(k):
        v = vectors[:, i, :]  # [B, n]
        for u in ortho:
            proj = (v * u).sum(dim=-1, keepdim=True)  # [B, 1]
            v = v - proj * u
        v = v / (v.norm(dim=-1, keepdim=True) + 1e-8)
        ortho.append(v)
    return torch.stack(ortho, dim=1)  # [B, k, n]


def wedge_product_2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Wedge product of two vectors -> bivector (grade 2).

    Returns the antisymmetric outer product a^b as an antisymmetric matrix.

    Args:
        a: [..., n]
        b: [..., n]
    Returns:
        bivector: [..., n, n] antisymmetric matrix
    """
    return a.unsqueeze(-1) * b.unsqueeze(-2) - b.unsqueeze(-1) * a.unsqueeze(-2)


def inner_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Inner (dot) product of two vectors -> scalar (grade 0).

    Args:
        a: [..., n]
        b: [..., n]
    Returns:
        scalar: [...]
    """
    return (a * b).sum(dim=-1)


def geometric_product_vectors(a: torch.Tensor, b: torch.Tensor):
    """Geometric product of two vectors = inner + outer.

    ab = a . b + a ^ b
    Grade 0 part: a . b (scalar)
    Grade 2 part: a ^ b (bivector)

    Args:
        a: [..., n]
        b: [..., n]
    Returns:
        grade_0: [...] scalar part
        grade_2: [..., n, n] bivector part (antisymmetric)
    """
    grade_0 = inner_product(a, b)
    grade_2 = wedge_product_2(a, b)
    return grade_0, grade_2


def blade_from_vectors(vectors: torch.Tensor) -> torch.Tensor:
    """Compute the norm (magnitude) of a blade defined by k vectors.

    The blade magnitude = sqrt(det(V^T V)) where V = [v1, v2, ..., vk].
    This is the k-dimensional volume spanned by the vectors.

    Args:
        vectors: [..., k, n] — k vectors in R^n

    Returns:
        magnitude: [...] blade magnitude
    """
    # Gram matrix
    G = torch.einsum('...in,...jn->...ij', vectors, vectors)  # [..., k, k]
    return torch.sqrt(torch.clamp(torch.det(G), min=1e-12))


def blade_cosine(vectors_a: torch.Tensor, vectors_b: torch.Tensor) -> torch.Tensor:
    """Cosine of angle between two blades of the same grade.

    cos(angle) = |det(A^T B)| / (|A| |B|)

    Args:
        vectors_a: [..., k, n]
        vectors_b: [..., k, n]

    Returns:
        cosine: [...] in [0, 1]
    """
    # Cross Gram matrix
    AB = torch.einsum('...in,...jn->...ij', vectors_a, vectors_b)  # [..., k, k]
    cross_det = torch.abs(torch.det(AB))

    mag_a = blade_from_vectors(vectors_a)
    mag_b = blade_from_vectors(vectors_b)

    return cross_det / (mag_a * mag_b + 1e-12)


class SparseMultivector(nn.Module):
    """A sparse representation of a Clifford algebra element.

    Stores a set of weighted blades up to grade k_max.
    Each blade of grade g is represented by g orthonormal vectors.

    This avoids materializing the full 2^n algebra.
    """

    def __init__(self, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        self.n = cfg.n_ambient
        self.m = cfg.m_blades
        self.k_max = cfg.k_max_grade

    @staticmethod
    def from_subspace(vectors: torch.Tensor, weight: torch.Tensor = None):
        """Create a blade from a set of spanning vectors.

        Args:
            vectors: [k, n] — k vectors defining the blade
            weight: scalar weight (default 1.0)

        Returns:
            orthonormal vectors and weight
        """
        # QR orthogonalization (stable, differentiable)
        Q, R = torch.linalg.qr(vectors.T)  # Q: [n, k]
        Q = Q.T  # [k, n]

        # Weight = product of R diagonal (captures scale)
        if weight is None:
            weight = torch.prod(torch.diag(R).abs())

        return Q, weight


class CliffordInteractionFeatures(nn.Module):
    """Compute interaction features between two volumes using Clifford algebra.

    Takes learned subspace bases for each volume and computes:
    - Grade 0: scalar overlap (inner product / angle)
    - Grade 2: bivector (plane of interaction)
    - Distance and alignment features

    Output: interaction feature vector.
    """

    def __init__(self, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg

        # For each grade, project latent code to subspace basis vectors
        self.subspace_projectors = nn.ModuleList([
            nn.Linear(cfg.d_latent, g * cfg.n_ambient)
            for g in range(1, cfg.k_max_grade + 1)
        ])

        # Number of scalar features we extract:
        # - k_max_grade cosine values (one per grade)
        # - k_max_grade magnitude products
        # - 1 distance
        # - 1 scale ratio
        # - 1 orient alignment
        n_raw_features = 2 * cfg.k_max_grade + 3
        self.feature_mlp = nn.Sequential(
            nn.Linear(n_raw_features, cfg.d_interact),
            nn.LayerNorm(cfg.d_interact),
            nn.SiLU(),
            nn.Linear(cfg.d_interact, cfg.d_interact),
        )

    def extract_blades(self, z: torch.Tensor):
        """Extract blades of each grade from latent code.

        Uses Gram-Schmidt instead of QR for MPS compatibility.

        Args:
            z: [B, d_latent]

        Returns:
            blades: list of [B, g, n] orthonormal blade vectors, g=1..k_max
        """
        blades = []
        for g, proj in enumerate(self.subspace_projectors, start=1):
            raw = proj(z).reshape(z.shape[0], g, self.cfg.n_ambient)  # [B, g, n]
            # Gram-Schmidt orthogonalization (MPS-compatible)
            ortho = _gram_schmidt(raw)  # [B, g, n]
            blades.append(ortho)
        return blades

    def forward(
        self,
        z_i: torch.Tensor,
        z_j: torch.Tensor,
        center_i: torch.Tensor,
        center_j: torch.Tensor,
        scale_i: torch.Tensor,
        scale_j: torch.Tensor,
        orient_i: torch.Tensor = None,
        orient_j: torch.Tensor = None,
    ) -> torch.Tensor:
        """Compute Clifford interaction features between volume pairs.

        Args:
            z_i, z_j: [B, d_latent]
            center_i, center_j: [B, n]
            scale_i, scale_j: [B, n]
            orient_i, orient_j: [B, n_orient_params] or None

        Returns:
            phi: [B, d_interact]
        """
        blades_i = self.extract_blades(z_i)
        blades_j = self.extract_blades(z_j)

        features = []

        # Per-grade features
        for bi, bj in zip(blades_i, blades_j):
            cos = blade_cosine(bi, bj)                  # [B]
            mag_i = blade_from_vectors(bi)               # [B]
            mag_j = blade_from_vectors(bj)               # [B]
            features.append(cos)
            features.append(mag_i * mag_j)

        # Distance
        dist = (center_i - center_j).norm(dim=-1)       # [B]
        features.append(dist)

        # Scale ratio
        scale_ratio = (scale_i.log() - scale_j.log()).norm(dim=-1)  # [B]
        features.append(scale_ratio)

        # Orient alignment (cosine similarity of orientation params)
        if orient_i is not None and orient_j is not None:
            orient_cos = torch.cosine_similarity(orient_i, orient_j, dim=-1)  # [B]
            features.append(orient_cos)
        else:
            features.append(torch.zeros(z_i.shape[0], device=z_i.device))

        raw = torch.stack(features, dim=-1)              # [B, n_raw_features]
        return self.feature_mlp(raw)                     # [B, d_interact]
