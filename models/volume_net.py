"""
VolumeNet — full model assembly for Option B training.

Option B: supervised on structured relationships (WordNet hypernyms).
Each concept gets a learnable volume. The model learns volumes such that
hypernym relationships correspond to volumetric containment.

"dog is-a animal" → containment(V_dog, V_animal) ≈ 1.0
"dog is-a cat"    → containment(V_dog, V_cat) ≈ 0.0
"""

import torch
import torch.nn as nn
from config import VolumeNetConfig
from core.volume_descriptor import VolumeBank
from core.implicit_decoder import ImplicitDecoder
from core.clifford_sparse import CliffordInteractionFeatures
from layers.sheaf_diffusion import SheafDiffusionBlock
from layers.set_operations import SetOperations


class VolumeNet(nn.Module):
    """VolumeNet for Option B: relationship-supervised volume learning."""

    def __init__(self, n_concepts: int, cfg: VolumeNetConfig):
        super().__init__()
        self.cfg = cfg

        # Core components
        self.volumes = VolumeBank(n_concepts, cfg)
        self.decoder = ImplicitDecoder(cfg)
        self.clifford = CliffordInteractionFeatures(cfg)
        self.set_ops = SetOperations(cfg)

        # Interaction blocks
        self.sheaf_blocks = nn.ModuleList([
            SheafDiffusionBlock(cfg) for _ in range(cfg.n_interaction_blocks)
        ])

    def get_edge_features(self, z, centers, scales):
        """Return a function that computes Clifford interaction features for edges."""
        def compute(src_idx, dst_idx):
            return self.clifford(
                z[src_idx], z[dst_idx],
                centers[src_idx], centers[dst_idx],
                scales[src_idx], scales[dst_idx],
            )
        return compute

    def run_interaction(self, concept_ids: torch.Tensor) -> torch.Tensor:
        """Run sheaf diffusion to refine volume latent codes via interaction.

        Args:
            concept_ids: [N] indices of concepts in this batch

        Returns:
            z_refined: [N, d_latent] refined latent codes
        """
        z = self.volumes.get_latent(concept_ids)          # [N, d_latent]
        centers = self.volumes.get_center(concept_ids)     # [N, n]
        scales = self.volumes.scale(concept_ids)           # [N, n]

        edge_features_fn = self.get_edge_features(z, centers, scales)

        for block in self.sheaf_blocks:
            z = block(z, centers, scales, edge_features_fn)
            # Recompute edge features with updated z
            edge_features_fn = self.get_edge_features(z, centers, scales)

        return z

    def containment(
        self,
        child_ids: torch.Tensor,
        parent_ids: torch.Tensor,
        use_interaction: bool = True,
    ) -> torch.Tensor:
        """Compute containment scores: is child contained in parent?

        Args:
            child_ids: [B] concept indices (the inner volume)
            parent_ids: [B] concept indices (the outer volume)
            use_interaction: whether to run sheaf diffusion first

        Returns:
            scores: [B] containment scores in [0, 1]
        """
        if use_interaction:
            # Gather all unique concepts and run interaction
            all_ids = torch.unique(torch.cat([child_ids, parent_ids]))
            z_refined = self.run_interaction(all_ids)

            # Map back to child/parent indices
            id_to_idx = {cid.item(): i for i, cid in enumerate(all_ids)}
            child_local = torch.tensor([id_to_idx[c.item()] for c in child_ids],
                                       device=child_ids.device)
            parent_local = torch.tensor([id_to_idx[p.item()] for p in parent_ids],
                                        device=parent_ids.device)

            z_child = z_refined[child_local]
            z_parent = z_refined[parent_local]
        else:
            z_child = self.volumes.get_latent(child_ids)
            z_parent = self.volumes.get_latent(parent_ids)

        centers = self.volumes.get_center(child_ids)
        scales = self.volumes.scale(child_ids)

        return self.set_ops.containment_score(
            self.decoder, z_child, z_parent, centers, scales
        )

    def eikonal_loss(self, concept_ids: torch.Tensor) -> torch.Tensor:
        """Compute eikonal regularization for a set of concepts."""
        z = self.volumes.get_latent(concept_ids)
        centers = self.volumes.get_center(concept_ids)
        scales = self.volumes.scale(concept_ids)

        N = concept_ids.shape[0]
        n = self.cfg.n_ambient
        M = 32  # sample points for eikonal

        # Sample random points near each volume
        eps = torch.randn(N, M, n, device=z.device)
        x = centers.unsqueeze(1) + scales.unsqueeze(1) * eps

        return self.decoder.eikonal_loss(
            x.reshape(-1, n),
            z.unsqueeze(1).expand(-1, M, -1).reshape(-1, self.cfg.d_latent),
        )

    def forward(self, child_ids, parent_ids):
        """Forward pass: compute containment scores and losses.

        Args:
            child_ids: [B] child concept indices
            parent_ids: [B] parent concept indices

        Returns:
            scores: [B] containment scores
        """
        return self.containment(child_ids, parent_ids)
