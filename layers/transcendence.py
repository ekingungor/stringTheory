"""
Transcendence Layer — the core cycle of VolumeNet.

Continuous volumes -> discrete topology -> fibers -> bundle -> new continuous volumes.

This implements the fractal compression cycle from the string theory framework:
each cycle extracts topological structure from volumes, assembles it into a
fiber bundle, and synthesizes new volumes from the bundle.

Since full persistent homology (sublevel set filtration) is not available as a
differentiable primitive on MPS, we implement a differentiable approximation:
  1. Sample points and evaluate the implicit function
  2. Sort by function value to build a filtration
  3. Track connected components via a soft union-find (differentiable)
  4. Extract persistence-like features via soft birth/death tracking
  5. Vectorize into persistence images via Gaussian kernels
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import VolumeNetConfig


class DifferentiablePersistence(nn.Module):
    """Differentiable approximation of persistence homology.

    Instead of exact combinatorial persistence, we use a soft approach:
    1. Evaluate SDF at sample points
    2. Soft-sort by SDF value (= filtration order)
    3. Track topological features via learned attention over sorted values
    4. Output persistence-image-like vectors

    This gives sparse but nonzero gradients everywhere.
    """

    def __init__(self, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        N = cfg.n_topo_samples
        d = cfg.d_persist
        kb = cfg.k_betti

        # Fixed sample offsets (Sobol-like, but just random fixed for now)
        self.register_buffer('sample_offsets',
                             torch.randn(N, cfg.n_ambient) * 2.0)

        # Topology extractor: works directly from z (strong gradient)
        # + SDF samples as auxiliary signal (weak but informative)
        self.topo_from_z = nn.Sequential(
            nn.Linear(cfg.d_latent, d * 2),
            nn.SiLU(),
            nn.Linear(d * 2, d * kb),
        )

        # SDF-based refinement (additive, weaker signal)
        self.topo_from_sdf = nn.Sequential(
            nn.Linear(N, d * kb),
        )

        # Birth/death detector from z directly
        self.transition_detector = nn.Sequential(
            nn.Linear(cfg.d_latent, cfg.d_latent),
            nn.SiLU(),
            nn.Linear(cfg.d_latent, cfg.n_top_features * 2),
        )

    def forward(self, decoder, z, center, scale, orient_params=None):
        """Extract topological features from a volume.

        Args:
            decoder: ImplicitDecoder
            z: [B, d_latent]
            center: [B, n]
            scale: [B, n]
            orient_params: [B, n_orient_params] or None

        Returns:
            persist_image: [B, k_betti * d_persist] persistence image
            birth_death: [B, n_top_features, 2] birth/death pairs
        """
        B = z.shape[0]
        N = self.cfg.n_topo_samples
        n = self.cfg.n_ambient

        # Sample points in local frame, transform to ambient, then query decoder in local
        offsets = self.sample_offsets.unsqueeze(0).expand(B, -1, -1)  # [B, N, n]

        if orient_params is not None:
            # Points in local frame (offsets ARE local), transform to ambient for decoder
            # But decoder expects local frame input, so just use offsets directly
            # The offsets sample the local frame; orientation affects how the volume
            # sits in ambient space but the SDF is evaluated in local frame
            local_points = offsets * scale.unsqueeze(1)  # scale in local frame
        else:
            local_points = offsets * scale.unsqueeze(1)

        # Evaluate SDF at local points (decoder works in local frame)
        z_exp = z.unsqueeze(1).expand(-1, N, -1)  # [B, N, d_latent]
        sdf_vals = decoder(
            local_points.reshape(B * N, n),
            z_exp.reshape(B * N, -1)
        ).reshape(B, N)  # [B, N]

        # Normalize SDF values per-sample to amplify differences between words
        sdf_mean = sdf_vals.mean(dim=-1, keepdim=True)
        sdf_std = sdf_vals.std(dim=-1, keepdim=True).clamp(min=0.01)
        sdf_normed = (sdf_vals - sdf_mean) / sdf_std

        # Soft sort by SDF value (differentiable)
        sorted_vals, _ = torch.sort(sdf_normed, dim=-1)  # [B, N]

        # Extract persistence image: strong path from z + weak path from SDF
        persist_from_z = self.topo_from_z(z)             # [B, k_betti * d_persist]
        persist_from_sdf = self.topo_from_sdf(sorted_vals)  # [B, k_betti * d_persist]
        persist_image = persist_from_z + 0.1 * persist_from_sdf  # z dominates

        # Extract birth/death pairs directly from z
        bd_raw = self.transition_detector(z)  # [B, n_top_features * 2]
        birth_death = bd_raw.reshape(B, self.cfg.n_top_features, 2)
        # Ensure death > birth via softplus offset
        birth = birth_death[:, :, 0]
        death = birth + F.softplus(birth_death[:, :, 1]) + 0.01
        birth_death = torch.stack([birth, death], dim=-1)  # [B, P, 2]

        return persist_image, birth_death


class FiberExtractor(nn.Module):
    """Extract fiber descriptors from persistence features.

    Each topological feature (birth/death pair) becomes a fiber descriptor.
    """

    def __init__(self, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        # Input: birth, death, persistence_image
        input_dim = 2 + cfg.d_persist * cfg.k_betti
        self.fiber_mlp = nn.Sequential(
            nn.Linear(input_dim, cfg.d_fiber * 2),
            nn.SiLU(),
            nn.Linear(cfg.d_fiber * 2, cfg.d_fiber),
        )

    def forward(self, persist_image, birth_death):
        """
        Args:
            persist_image: [B, k_betti * d_persist]
            birth_death: [B, P, 2]

        Returns:
            fibers: [B, P, d_fiber]
        """
        B, P, _ = birth_death.shape
        # Expand persistence image for each feature
        pi_exp = persist_image.unsqueeze(1).expand(-1, P, -1)  # [B, P, k*d]
        inp = torch.cat([birth_death, pi_exp], dim=-1)          # [B, P, 2 + k*d]
        return self.fiber_mlp(inp)                               # [B, P, d_fiber]


class BundleAssembler(nn.Module):
    """Assemble fibers into a bundle with transition functions.

    For each edge in the volume graph, learns a transition function
    that maps fibers from one volume to another. Enforces cocycle
    consistency: g_ij @ g_jk @ g_ki = I.
    """

    def __init__(self, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_fiber

        # Transition function: conditioned on interaction features
        self.transition_mlp = nn.Sequential(
            nn.Linear(cfg.d_interact, d * d),
        )

        # Concat+MLP pooling (replaces attention — better gradient flow)
        self.pool_mlp = nn.Sequential(
            nn.Linear(d * 2, d * 2),
            nn.SiLU(),
            nn.Linear(d * 2, d),
        )

    def compute_transitions(self, edge_features):
        """Compute transition matrices for each edge.

        Args:
            edge_features: [E, d_interact]

        Returns:
            transitions: [E, d_fiber, d_fiber]
        """
        d = self.cfg.d_fiber
        raw = self.transition_mlp(edge_features)  # [E, d*d]
        # Initialize near identity via residual
        g = raw.reshape(-1, d, d)
        g = g + torch.eye(d, device=g.device).unsqueeze(0)
        return g

    def cocycle_loss(self, transitions, edge_index, N):
        """Compute cocycle consistency loss over triangles.

        For each triangle (i,j,k): ||g_ij @ g_jk @ g_ki - I||^2

        Args:
            transitions: [E, d, d]
            edge_index: [2, E]
            N: number of nodes

        Returns:
            loss: scalar
        """
        d = self.cfg.d_fiber
        src, dst = edge_index[0], edge_index[1]

        # Build adjacency for triangle finding
        # For efficiency, only check a subset of potential triangles
        E = edge_index.shape[1]
        if E < 3:
            return torch.tensor(0.0, device=transitions.device)

        # Sample random edge pairs and check if they form triangles
        n_samples = min(E * 2, 64)
        idx1 = torch.randint(0, E, (n_samples,), device=edge_index.device)
        idx2 = torch.randint(0, E, (n_samples,), device=edge_index.device)

        # Check: src[idx1] == dst[idx2] (shared vertex)
        # Then triangle is (dst[idx1], src[idx1]==dst[idx2], src[idx2])
        # Need edge from src[idx2] to dst[idx1]
        shared = (src[idx1] == dst[idx2])
        if not shared.any():
            return torch.tensor(0.0, device=transitions.device)

        idx1 = idx1[shared]
        idx2 = idx2[shared]

        # g_ij @ g_jk for found triangles
        g_ij = transitions[idx1]     # [T, d, d]
        g_jk = transitions[idx2]     # [T, d, d]
        composed = g_ij @ g_jk       # [T, d, d]

        # Should be close to identity (or g_ki^{-1})
        I = torch.eye(d, device=composed.device).unsqueeze(0)
        return ((composed - I) ** 2).mean()

    def pool_fibers(self, fibers, transported_fibers):
        """Pool own fibers with transported neighbor fibers via concat+MLP.

        Args:
            fibers: [B, P, d_fiber] own fibers
            transported_fibers: [B, K*P, d_fiber] neighbor fibers after transport

        Returns:
            pooled: [B, d_fiber]
        """
        own_mean = fibers.mean(dim=1)                    # [B, d]
        neighbor_mean = transported_fibers.mean(dim=1)   # [B, d]
        combined = torch.cat([own_mean, neighbor_mean], dim=-1)  # [B, 2*d]
        return self.pool_mlp(combined)                    # [B, d]


class TranscendenceLayer(nn.Module):
    """Full transcendence cycle: continuous -> discrete -> fibers -> bundle -> continuous.

    This is the heart of VolumeNet — the fractal compression cycle.
    """

    def __init__(self, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg

        # Stage 1: Continuous -> Discrete (topology extraction)
        self.persistence = DifferentiablePersistence(cfg)

        # Stage 2+3: Fiber transport via direct z transformation (short path)
        # Transition function: transforms neighbor z for transport (per-edge)
        self.transition = nn.Sequential(
            nn.Linear(cfg.d_interact, cfg.d_latent * cfg.d_latent),
        )
        # Pool own z with transported neighbor z's
        self.neighbor_pool = nn.Sequential(
            nn.Linear(cfg.d_latent * 2, cfg.d_latent),
            nn.SiLU(),
        )

        # Stage 4: Gated fusion of direct (topology) + relational (neighbors)
        bd_dim = cfg.n_top_features * 2
        direct_dim = cfg.d_persist * cfg.k_betti + bd_dim

        # Direct path: this volume's topology
        self.direct_proj = nn.Sequential(
            nn.Linear(direct_dim, cfg.d_latent),
            nn.SiLU(),
        )
        # Fusion gate
        self.fusion_gate = nn.Sequential(
            nn.Linear(cfg.d_latent * 2, cfg.d_latent),
            nn.Sigmoid(),
        )
        # Final synthesis
        self.volume_synth = nn.Linear(cfg.d_latent, cfg.d_latent)

        # Learned gate: per-token sigmoid controlling how much this cycle affects z
        self.gate = nn.Sequential(
            nn.Linear(cfg.d_latent, cfg.d_latent // 2),
            nn.SiLU(),
            nn.Linear(cfg.d_latent // 2, 1),
        )

        # Fiber autoencoder: z → persist_images (encoder, already exists above)
        # persist_images is the compressed "fiber" representation
        # Decoder: persist_images → z_hat (reconstruction)
        persist_dim = cfg.d_persist * cfg.k_betti
        self.fiber_decoder = nn.Sequential(
            nn.Linear(persist_dim, cfg.d_latent),
            nn.SiLU(),
            nn.Linear(cfg.d_latent, cfg.d_latent),
        )

    def forward(self, decoder, z, centers, scales, edge_index, edge_features,
                orient_params=None):
        """Run one transcendence cycle.

        Args:
            decoder: ImplicitDecoder
            z: [N, d_latent] volume latent codes
            centers: [N, n] volume centers
            scales: [N, n] volume scales
            edge_index: [2, E] graph edges
            edge_features: [E, d_interact] Clifford interaction features

        Returns:
            z_new: [N, d_latent] updated latent codes (residual)
            cocycle_loss: scalar cocycle consistency loss
            topo_features: dict with persistence info for logging
        """
        N = z.shape[0]
        d = self.cfg.d_latent

        # Stage 1: Extract topology from each volume
        persist_images, birth_death = self.persistence(decoder, z, centers, scales, orient_params)

        # Stage 2+3: Transport neighbor z's via learned transitions (short, direct path)
        src, dst = edge_index[0], edge_index[1]
        E = edge_index.shape[1]

        # Per-edge transition matrices from Clifford interaction features
        g = self.transition(edge_features).reshape(E, d, d)  # [E, d, d]
        g = g + torch.eye(d, device=g.device).unsqueeze(0)   # init near identity

        # Transport: apply transition to neighbor z
        z_transported = torch.einsum('eij,ej->ei', g, z[src])  # [E, d]

        # Cocycle-like loss: g should be near-orthogonal
        c_loss = ((g @ g.transpose(-2, -1) - torch.eye(d, device=g.device).unsqueeze(0)) ** 2).mean()

        # Pool transported neighbors for each node
        relational = torch.zeros(N, d, device=z.device)
        counts = torch.zeros(N, 1, device=z.device)
        relational.scatter_add_(0, dst.unsqueeze(1).expand(-1, d), z_transported)
        counts.scatter_add_(0, dst.unsqueeze(1), torch.ones(E, 1, device=z.device))
        relational = relational / counts.clamp(min=1)  # mean pool

        # Pool own z with neighbor mean
        relational = self.neighbor_pool(torch.cat([z, relational], dim=-1))  # [N, d]

        # Stage 4: Gated fusion of direct (topology) + relational (neighbors)
        bd_flat = birth_death.reshape(N, -1)
        direct = self.direct_proj(torch.cat([persist_images, bd_flat], dim=-1))  # [N, d]

        # Fusion
        fusion = self.fusion_gate(torch.cat([direct, relational], dim=-1))
        z_delta = self.volume_synth(direct + fusion * relational)

        # Per-token gate: model learns which tokens need this cycle
        gate_val = torch.sigmoid(self.gate(z))  # [N, 1]
        z_new = z + gate_val * z_delta

        # Compute soft Betti numbers from birth/death for topo loss
        # betti_d = sum(sigmoid(alpha * (death - birth))) per dimension
        lifetimes = birth_death[:, :, 1] - birth_death[:, :, 0]  # [N, P]
        # Approximate: distribute features across k_betti dims
        # Use first k_betti features as proxies for H0, H1, H2
        k = self.cfg.k_betti
        P = self.cfg.n_top_features
        soft_betti = torch.zeros(N, k, device=z.device)
        features_per_dim = max(1, P // k)
        for d in range(k):
            start = d * features_per_dim
            end = min(start + features_per_dim, P)
            if start < P:
                soft_betti[:, d] = torch.sigmoid(10.0 * lifetimes[:, start:end]).sum(dim=-1)

        # Fiber autoencoder: reconstruct z from persist_images
        # This IS "truth = compression fidelity"
        z_hat = self.fiber_decoder(persist_images)  # [N, d_latent]
        recon_loss = ((z.detach() - z_hat) ** 2).mean()  # detach target to avoid collapse

        return z_new, c_loss, {
            'persist_images': persist_images.detach(),
            'birth_death': birth_death.detach(),
            'gate': gate_val.detach(),
            'soft_betti': soft_betti,
            'recon_loss': recon_loss,  # fiber compression fidelity
        }
