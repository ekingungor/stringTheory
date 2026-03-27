"""
VolumeNet Full — complete architecture as specified in DESIGN.md.

Pipeline:
  Input tokens
    -> Volume Embedding (tokens -> VolumeDescriptors)
    -> Volume Interaction Block x N (Clifford + Sheaf Diffusion)
    -> Transcendence Layer x N_cycles (the core cycle)
    -> Volume Readout (VolumeDescriptors -> token logits)

Every component from the design is present.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import VolumeNetConfig
from core.implicit_decoder import ImplicitDecoder
from core.clifford_sparse import CliffordInteractionFeatures
from layers.sheaf_diffusion import SheafDiffusionLayer
from layers.transcendence import TranscendenceLayer


# --- Volume Embedding (Section 3.2) ---

class VolumeEmbedding(nn.Module):
    """Convert tokens to VolumeDescriptors via contextual encoding."""

    def __init__(self, vocab_size: int, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.token_embed = nn.Embedding(vocab_size, d)
        self.pos_embed = nn.Embedding(2048, d)

        # Contextual encoder (causal transformer)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=d * 4,
            dropout=0.1, activation='gelu', batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.n_embed_layers)

        # Project to volume descriptor components
        self.to_z = nn.Linear(d, cfg.d_latent)
        self.to_center = nn.Linear(d, cfg.n_ambient)
        self.to_scale = nn.Linear(d, cfg.n_ambient)
        self.to_orient = nn.Linear(d, cfg.n_orient_params)
        self.to_topo = nn.Linear(d, cfg.k_betti)

    def forward(self, token_ids):
        """
        Args:
            token_ids: [B, L]
        Returns:
            z: [B, L, d_latent]
            centers: [B, L, n]
            scales: [B, L, n]
            orients: [B, L, n_orient_params]
            topo_sigs: [B, L, k_betti]
        """
        B, L = token_ids.shape
        pos = torch.arange(L, device=token_ids.device)

        h = self.token_embed(token_ids) + self.pos_embed(pos)

        # Causal mask
        mask = nn.Transformer.generate_square_subsequent_mask(L, device=h.device)
        h = self.encoder(h, mask=mask, is_causal=True)

        z = self.to_z(h)
        centers = self.to_center(h)
        scales = F.softplus(self.to_scale(h)) + 0.1
        orients = self.to_orient(h)
        topo_sigs = F.softplus(self.to_topo(h))

        return z, centers, scales, orients, topo_sigs


# --- Volume Interaction Block (Section 3.3 + 3.4) ---

class VolumeInteractionBlock(nn.Module):
    """One block of Clifford interaction + sheaf diffusion."""

    def __init__(self, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        self.clifford = CliffordInteractionFeatures(cfg)

        # Sheaf diffusion steps
        self.to_stalk = nn.Linear(cfg.d_latent, cfg.d_stalk)
        self.from_stalk = nn.Linear(cfg.d_stalk, cfg.d_latent)
        self.diffusion_steps = nn.ModuleList([
            SheafDiffusionLayer(cfg) for _ in range(cfg.t_sheaf)
        ])

        # Learned sheaf residual scale (init 0.1, model can increase if needed)
        self.sheaf_scale = nn.Parameter(torch.tensor(0.1))

        self.norm = nn.LayerNorm(cfg.d_latent)

    def build_causal_knn_graph(self, centers, scales, seq_positions):
        """Build KNN graph with causal masking.

        Args:
            centers: [N, n]
            scales: [N, n]
            seq_positions: [N] position in sequence (for causal mask)

        Returns:
            edge_index: [2, E]
        """
        N = centers.shape[0]
        K = min(self.cfg.k_neighbors, N - 1)

        diff = centers.unsqueeze(0) - centers.unsqueeze(1)
        avg_scale = (scales.unsqueeze(0) + scales.unsqueeze(1)) / 2
        dist = (diff / avg_scale).norm(dim=-1)

        # Causal mask: can only attend to earlier or same positions
        pos_i = seq_positions.unsqueeze(0).expand(N, -1)  # [N, N]
        pos_j = seq_positions.unsqueeze(1).expand(-1, N)  # [N, N]
        causal = (pos_j > pos_i)  # True = future = block
        dist = dist.masked_fill(causal, float('inf'))
        dist.fill_diagonal_(float('inf'))

        _, knn_idx = dist.topk(K, dim=-1, largest=False)
        src = torch.arange(N, device=centers.device).unsqueeze(1).expand(-1, K).reshape(-1)
        dst = knn_idx.reshape(-1)
        return torch.stack([src, dst], dim=0)

    def forward(self, z, centers, scales, seq_positions, orients=None):
        """
        Args:
            z: [N, d_latent]
            centers: [N, n]
            scales: [N, n]
            seq_positions: [N] position indices for causal mask
            orients: [N, n_orient_params] or None

        Returns:
            z_new: [N, d_latent]
            edge_index: [2, E]
            edge_features: [E, d_interact]
        """
        edge_index = self.build_causal_knn_graph(centers, scales, seq_positions)

        # Clifford interaction features (including orient alignment)
        src, dst = edge_index[0], edge_index[1]
        edge_features = self.clifford(
            z[src], z[dst],
            centers[src], centers[dst],
            scales[src], scales[dst],
            orients[src] if orients is not None else None,
            orients[dst] if orients is not None else None,
        )

        # Sheaf diffusion with learned residual scale
        h = self.to_stalk(z)
        for step in self.diffusion_steps:
            h = step(h, edge_index, edge_features)
        z_new = self.norm(z + self.sheaf_scale * self.from_stalk(h))

        return z_new, edge_index, edge_features


# --- Volume Readout (Section 3.7) ---

class VolumeReadout(nn.Module):
    """Volume-aware readout: prediction goes THROUGH volume geometry.

    Instead of using z as a flat vector, we probe the volume's shape
    via the SDF decoder and use the resulting fingerprint for prediction.
    This forces volumes to be clear (sharp boundaries) and distinct
    (different shapes) because the readout DEPENDS on volume geometry.
    """

    def __init__(self, vocab_size: int, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        n_probes = cfg.n_topo_samples  # reuse same count as persistence

        # Fixed probe points in ambient space (shared across all volumes)
        self.register_buffer('probes', torch.randn(n_probes, cfg.n_ambient))

        # Fingerprint = SDF values at probe points (n_probes) + z
        fingerprint_dim = n_probes + cfg.d_latent

        self.head = nn.Sequential(
            nn.LayerNorm(fingerprint_dim),
            nn.Linear(fingerprint_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, vocab_size),
        )

    def forward(self, z, decoder):
        """
        Args:
            z: [B, L, d_latent]
            decoder: ImplicitDecoder
        Returns:
            logits: [B, L, vocab_size]
        """
        B, L, d = z.shape
        N = self.probes.shape[0]

        # Probe each volume: evaluate SDF at fixed points
        # probes: [N, n_ambient], z: [B, L, d_latent]
        z_exp = z.reshape(B * L, 1, d).expand(-1, N, -1).reshape(B * L * N, d)
        probes_exp = self.probes.unsqueeze(0).expand(B * L, -1, -1).reshape(B * L * N, -1)

        sdf_vals = decoder(probes_exp, z_exp).reshape(B, L, N)  # [B, L, N]

        # Fingerprint = SDF values + z (residual connection preserves z info)
        fingerprint = torch.cat([sdf_vals, z], dim=-1)  # [B, L, N + d_latent]

        return self.head(fingerprint)


# --- Full Model ---

class VolumeNetFull(nn.Module):
    """Complete VolumeNet with all components from DESIGN.md.

    Embedding -> Interaction Blocks -> Transcendence Cycles -> Readout
    """

    def __init__(self, vocab_size: int, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size

        # Components
        self.embedding = VolumeEmbedding(vocab_size, cfg)
        self.decoder = ImplicitDecoder(cfg)

        # Interaction blocks
        self.interaction_blocks = nn.ModuleList([
            VolumeInteractionBlock(cfg) for _ in range(cfg.n_interaction_blocks)
        ])

        # Transcendence cycles
        self.transcendence_cycles = nn.ModuleList([
            TranscendenceLayer(cfg) for _ in range(cfg.n_transcendence_cycles)
        ])

        # Readout
        self.readout = VolumeReadout(vocab_size, cfg)

    def forward(self, token_ids):
        """Full forward pass.

        Args:
            token_ids: [B, L]

        Returns:
            logits: [B, L, vocab_size]
            aux_losses: dict of auxiliary losses
        """
        B, L = token_ids.shape

        # 1. Embed tokens as volumes
        z, centers, scales, orients, topo_sigs = self.embedding(token_ids)

        # Flatten for graph operations
        z_flat = z.reshape(B * L, -1)
        centers_flat = centers.reshape(B * L, -1)
        scales_flat = scales.reshape(B * L, -1)
        orients_flat = orients.reshape(B * L, -1)
        topo_sigs_flat = topo_sigs.reshape(B * L, -1)

        # Sequence positions for causal mask (within each batch element)
        seq_pos = torch.arange(L, device=token_ids.device).unsqueeze(0).expand(B, -1)
        seq_pos_flat = seq_pos.reshape(B * L)

        # Separate batches by adding large offset to centers (prevents cross-batch edges)
        batch_ids = torch.arange(B, device=token_ids.device).unsqueeze(1).expand(-1, L).reshape(B * L)
        centers_separated = centers_flat.clone()
        centers_separated = centers_separated + batch_ids.unsqueeze(1).float() * 100.0

        # 2. Interaction blocks
        edge_index = None
        edge_features = None
        for block in self.interaction_blocks:
            z_flat, edge_index, edge_features = block(
                z_flat, centers_separated, scales_flat, seq_pos_flat, orients_flat
            )

        # 3. Transcendence cycles
        total_cocycle_loss = torch.tensor(0.0, device=z_flat.device)
        total_topo_loss = torch.tensor(0.0, device=z_flat.device)
        total_recon_loss = torch.tensor(0.0, device=z_flat.device)
        for cycle in self.transcendence_cycles:
            z_flat, c_loss, topo_info = cycle(
                self.decoder, z_flat, centers_flat, scales_flat,
                edge_index, edge_features, orients_flat
            )
            total_cocycle_loss = total_cocycle_loss + c_loss

            # Topo loss: volume's actual topology should match its target topo_sig
            if self.training and 'soft_betti' in topo_info:
                topo_loss = ((topo_info['soft_betti'] - topo_sigs_flat) ** 2).mean()
                total_topo_loss = total_topo_loss + topo_loss

            # Fiber reconstruction loss: truth = compression fidelity
            if 'recon_loss' in topo_info:
                total_recon_loss = total_recon_loss + topo_info['recon_loss']

        # Normalize by cycle count
        n_cycles = len(self.transcendence_cycles)
        total_recon_loss = total_recon_loss / max(n_cycles, 1)
        total_topo_loss = total_topo_loss / max(n_cycles, 1)
        total_cocycle_loss = total_cocycle_loss / max(n_cycles, 1)

        # 4. Readout (volume-aware: goes through SDF decoder)
        z_out = z_flat.reshape(B, L, -1)
        logits = self.readout(z_out, self.decoder)

        # 5. Auxiliary losses (only during training)
        aux_losses = {
            'cocycle': total_cocycle_loss,
            'topo': total_topo_loss,
            'recon': total_recon_loss,
        }

        if self.training:
            eik_idx = torch.randint(0, B * L, (min(32, B * L),), device=z_flat.device)
            z_sample = z_flat[eik_idx]
            s_sample = scales_flat[eik_idx]
            n_eik = 8
            # Sample in local frame directly (decoder works in local frame)
            eps = torch.randn(len(eik_idx), n_eik, self.cfg.n_ambient, device=z_flat.device)
            x_local = s_sample.unsqueeze(1) * eps
            aux_losses['eikonal'] = self.decoder.eikonal_loss(
                x_local.reshape(-1, self.cfg.n_ambient),
                z_sample.unsqueeze(1).expand(-1, n_eik, -1).reshape(-1, self.cfg.d_latent),
            )
        else:
            aux_losses['eikonal'] = torch.tensor(0.0, device=z_flat.device)

        return logits, aux_losses

    def loss(self, token_ids):
        """Compute total loss for language modeling.

        Args:
            token_ids: [B, L+1] (input is [:, :-1], target is [:, 1:])

        Returns:
            total_loss, metrics dict
        """
        inputs = token_ids[:, :-1]
        targets = token_ids[:, 1:]

        logits, aux = self.forward(inputs)

        # Primary: next token prediction
        ce_loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            targets.reshape(-1),
        )

        # Total loss
        total = (self.cfg.w_predict * ce_loss
                 + self.cfg.w_eikonal * aux['eikonal']
                 + self.cfg.w_cocycle * aux['cocycle']
                 + self.cfg.w_topo * aux['topo']
                 + self.cfg.w_recon * aux['recon'])

        metrics = {
            'loss': total.item(),
            'ce_loss': ce_loss.item(),
            'eikonal': aux['eikonal'].item(),
            'cocycle': aux['cocycle'].item(),
            'topo': aux['topo'].item(),
            'recon': aux['recon'].item(),
            'perplexity': torch.exp(ce_loss).item(),
        }

        return total, metrics
