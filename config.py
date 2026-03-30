"""
VolumeNet configuration — scaled for Apple M4 24GB RAM / MPS backend.
Full architecture including transcendence cycle.
"""

from dataclasses import dataclass


@dataclass
class VolumeNetConfig:
    # --- Ambient space ---
    n_ambient: int = 8

    # --- Volume descriptor ---
    d_latent: int = 96
    k_betti: int = 3

    # --- Implicit decoder ---
    d_freq: int = 192
    freq_sigma: float = 3.0
    decoder_width: int = 192
    decoder_depth: int = 4
    decoder_skip_at: int = 2

    # --- Clifford algebra ---
    m_blades: int = 6
    k_max_grade: int = 2

    # --- Sheaf diffusion ---
    d_stalk: int = 96
    t_sheaf: int = 1
    k_neighbors: int = 5

    # --- Interaction ---
    d_interact: int = 96
    n_probe_points: int = 16
    n_probe_iters: int = 2

    # --- Set operations ---
    beta_csg: float = 10.0
    n_containment_samples: int = 64

    # --- Transcendence ---
    n_topo_samples: int = 48
    d_persist: int = 48
    d_fiber: int = 48
    n_top_features: int = 4
    n_transcendence_cycles: int = 3
    sigma_persist: float = 0.5

    # --- Volume embedding (for LM) ---
    d_model: int = 192
    n_embed_layers: int = 2

    # --- WordNet (Option B) ---
    n_wordnet_concepts: int = 2000
    train_split: float = 0.8

    # --- Training ---
    batch_size: int = 4
    seq_len: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-5
    n_epochs: int = 100
    n_interaction_blocks: int = 1

    # --- Loss weights ---
    w_predict: float = 1.0          # primary: next token prediction
    w_containment: float = 1.0      # containment BCE (Option B)
    w_eikonal: float = 0.1
    w_cocycle: float = 0.1
    w_topo: float = 0.05
    w_recon: float = 0.01           # fiber compression fidelity (low weight to avoid explosion)

    # --- Device ---
    device: str = "mps"

    @property
    def n_orient_params(self) -> int:
        return self.n_ambient * (self.n_ambient - 1) // 2

    @property
    def rff_output_dim(self) -> int:
        return 2 * self.d_freq

    @property
    def decoder_input_dim(self) -> int:
        return self.rff_output_dim + self.d_latent
