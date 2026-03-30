# VolumeNet

**A neural architecture where tokens live as geometric volumes in high-dimensional space, not flat vectors.**

The core idea: meaning is topological structure. Instead of embedding words as points, this model embeds them as *signed-distance-function volumes* — regions with boundaries, interiors, and mutual containment. Linguistic relationships (hypernymy, entailment, analogy) become geometric relations between volumes.

---

## Motivation

Standard transformer embeddings are pointers without geometry: `cat` and `animal` are just two vectors whose dot product happens to be large after training. There is no mechanism that forces the model to represent the *containment* relation `cat ⊂ animal` as an actual geometric fact.

This project encodes that structure directly:

- Words map to **volumetric regions** in R^n defined by a shared implicit decoder (SDF).
- Containment is measured by a **Monte Carlo soft containment score** on those SDFs.
- Geometric relationships are computed with **sparse Clifford algebra** (blade products, not full 2^n materialization).
- Context propagates via **sheaf diffusion** — each edge has its own restriction map, naturally encoding asymmetric relations.
- A **transcendence cycle** bridges continuous volumes and discrete topology (persistent homology → fiber bundles → new volumes).

---

## Architecture

```
Token IDs
    │
    ▼
VolumeEmbedding          — projects to (z, center, scale, orientation, topo_sig)
    │
    ▼
VolumeInteractionBlock × N
    ├── CliffordInteraction  — grade-0/1/2 blade features between volume pairs
    └── SheafDiffusion       — edge-conditioned restriction maps on K-NN graph
    │
    ▼
TranscendenceLayer × K   — continuous → persistence diagram → fiber bundle → continuous
    │
    ▼
VolumeReadout            — queries shared SDF decoder; logits from geometry
```

### Key components

| Component | File | Description |
|---|---|---|
| Implicit SDF decoder | `core/implicit_decoder.py` | Shared MLP with RFF encoding; `gradient()` + eikonal loss |
| Volume descriptor | `core/volume_descriptor.py` | Per-concept (z, center, scale, SO(n) orientation, topo signature) |
| Sparse Clifford algebra | `core/clifford_sparse.py` | Blade products without materializing 2^n; MPS-compatible |
| Sheaf diffusion | `layers/sheaf_diffusion.py` | Asymmetric edge restriction maps; avoids oversmoothing |
| Differentiable CSG | `layers/set_operations.py` | Smooth union/intersection/containment via LogSumExp |
| Transcendence cycle | `layers/transcendence.py` | Persistent homology → fiber extractor → bundle assembler |
| Full model | `models/volume_net_full.py` | End-to-end pipeline; returns logits + aux losses |

### Loss function

```
L = L_predict + λ_eik · L_eikonal + λ_coc · L_cocycle + λ_top · L_topo + λ_rec · L_recon
```

- **L_eikonal** — enforces `|∇SDF| = 1` so volumes are valid distance functions
- **L_cocycle** — fiber bundle transition functions are consistent (g_ij · g_jk = g_ik)
- **L_topo** — predicted topological signature matches actual Betti numbers
- **L_recon** — fiber autoencoder reconstruction fidelity

---

## Training variants

Three supervision regimes, each with its own model and training script:

| Variant | Script | Supervision | Use case |
|---|---|---|---|
| A — Language model | `train_lm.py` | Next-token prediction | General language |
| B — Relationship | `train.py` | WordNet hypernym pairs | Explicit containment |
| C — Full pipeline | `train_full.py` | Next-token + all aux losses | Everything |

### Quickstart

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"

# Option A: language model on TinyStories / WikiText-2
python train_lm.py

# Option B: containment on WordNet
python train.py

# Option C: full architecture
python train_full.py
```

Training auto-detects Apple MPS, CUDA, or CPU. Rolling checkpoints are saved every 10 batches.

### Configuration

All hyperparameters live in `config.py` as a dataclass. Key knobs:

```python
n           = 8     # ambient space dimension
d_latent    = 96    # volume latent code
d_freq      = 192   # random Fourier features
m_blades    = 6     # Clifford blades per volume
n_cycles    = 3     # transcendence cycles
seq_len     = 32    # context window
```

---

## Theoretical background

The architecture is grounded in a formal framework developed from first principles — see [`docs/FRAMEWORK.md`](docs/FRAMEWORK.md) for the definitions and [`docs/DESIGN.md`](docs/DESIGN.md) for the full architecture spec with justifications.

Core claims:
- **Meaning = topological validity** of a volume structure
- **Truth = compression fidelity** — a sentence is true if it is predictable from context
- **Transcendence** = the transition from a discrete cyclic graph proof to a continuous manifold theorem (cycles → S¹)

---

## Repository structure

```
.
├── core/
│   ├── clifford_sparse.py      # Sparse Clifford algebra (blades, wedge products)
│   ├── implicit_decoder.py     # Shared neural SDF decoder
│   └── volume_descriptor.py    # Per-concept volume representation
├── layers/
│   ├── sheaf_diffusion.py      # Sheaf Laplacian message passing
│   ├── set_operations.py       # Differentiable CSG (union, intersection, containment)
│   └── transcendence.py        # Persistence → fiber bundle → volume cycle
├── data/
│   └── wordnet_loader.py       # WordNet hypernym dataset builder
├── models/
│   ├── volume_net.py           # Option B: containment-supervised
│   ├── volume_net_lm.py        # Option A: language model
│   └── volume_net_full.py      # Option C: full architecture with transcendence
├── docs/
│   ├── DESIGN.md               # Full architecture specification
│   └── FRAMEWORK.md            # Theoretical foundations
├── train.py / train_lm.py / train_full.py
├── visualize.py                # 2D SDF slices, PCA centers, containment heatmaps
└── config.py                   # All hyperparameters
```

---

## Requirements

- Python 3.10+
- PyTorch 2.0+ (MPS / CUDA / CPU)
- See `requirements.txt` for full list
