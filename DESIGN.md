# VolumeNet: Final Architecture Design

## 0. Philosophical Foundation

Current LLMs operate on token embeddings — flat vectors that are pointers to
meaning, not the meaning itself. VolumeNet operates on **volumes** in a
high-dimensional ambient space. Each concept is a region with shape, topology,
and spatial relationships to other regions.

**Core axioms (from string theory framework):**
- Words are lossy pointers to volume selections in a topological space
- Meaning = valid topological structure
- Truth = compression fidelity for prediction
- Understanding = a story whose unfolding matches what happens in the full space
- The mind compresses continuous volumes into discrete structures, which become
  building blocks for new continuous structures (the transcendence cycle)

The architecture directly implements these axioms.

---

## 1. Architecture Overview

```
Input (tokens, etc.)
    |
    v
[Volume Embedding Layer]     -- tokens -> VolumeDescriptors
    |
    v
[Volume Interaction Block] x N_blocks
    |-- Clifford Interaction   -- pairwise geometric relationships
    |-- Sheaf Diffusion        -- relational message passing
    |-- Set Operations         -- union, intersection, containment
    |
    v
[Transcendence Layer] x N_cycles
    |-- Persistent Homology    -- continuous -> discrete
    |-- Fiber Extraction       -- discrete -> fibers
    |-- Bundle Assembly        -- fibers -> bundle
    |-- Volume Synthesis       -- bundle -> new continuous volume
    |
    v
[Volume Readout Layer]        -- VolumeDescriptors -> output
```

**Hyperparameters (defaults):**

| Symbol       | Value | Description                          |
|--------------|-------|--------------------------------------|
| n            | 16    | Ambient space dimension              |
| d_latent     | 256   | Volume latent code dimension         |
| d_freq       | 512   | Random Fourier feature dimension     |
| d_stalk      | 256   | Sheaf stalk dimension                |
| d_fiber      | 64    | Fiber descriptor dimension           |
| N_blocks     | 6     | Number of interaction blocks         |
| N_cycles     | 1-3   | Transcendence cycles (curriculum)    |
| N_sample     | 1024  | Probe points per volume              |
| M_blades     | 16    | Max blades in sparse Clifford repr   |
| k_max        | 4     | Max Clifford grade                   |
| T_sheaf      | 3     | Sheaf diffusion steps per block      |
| beta_csg     | 10.0  | Sharpness of smooth CSG ops          |
| K_neighbors  | 8     | Sheaf graph connectivity (top-K)     |

---

## 2. Data Structures

### 2.1 VolumeDescriptor

The fundamental data type. Each concept/token maps to one.

```python
@dataclass
class VolumeDescriptor:
    z:        Tensor  # [d_latent]        latent code -> parameterizes shape
    center:   Tensor  # [n]               position in ambient space
    scale:    Tensor  # [n]               anisotropic scale (positive)
    orient:   Tensor  # [n*(n-1)/2]       skew-symmetric params -> Cayley -> SO(n)
    topo_sig: Tensor  # [k_betti]         target Betti numbers (positive)
```

**Canonical coordinate transform** (before querying decoder):
```
x_local = diag(1/scale) @ R^T @ (x - center)

where R = Cayley(A) = (I - A)(I + A)^{-1},  A = skew(orient)
```

All components are unconstrained and differentiable:
- `scale` parameterized via softplus
- `orient` parameterized as free vector -> reshaped to skew-symmetric matrix
- `topo_sig` parameterized via softplus

### 2.2 Sparse Blade

Clifford algebra element stored as a collection of blades, not a full 2^n vector.

```python
@dataclass
class SparseBlade:
    vectors: Tensor  # [M_blades, grade, n]  -- each blade = wedge of `grade` vectors
    weights: Tensor  # [M_blades]             -- scalar coefficient per blade
    grades:  Tensor  # [M_blades]             -- integer grade of each blade
```

Storage: O(M_blades * k_max * n) per volume. For n=16, M=16, k=4: 1024 floats.

---

## 3. Components

### 3.1 Shared Implicit Decoder

A single MLP shared across all volumes. Given a point x and latent code z,
outputs a signed distance value. The zero-level-set defines the volume boundary.

```
f_theta: R^n x R^d_latent -> R

V = { x in R^n : f_theta(x_local, z) <= 0 }
```

**Architecture:**

```
Input: (x in R^n, z in R^d_latent)

1. Random Fourier Features (fixed, not learned):
   gamma(x) = [sin(Bx), cos(Bx)]     B ~ N(0, sigma^2 I),  B in R^{d_freq x n}
   Output: R^{2*d_freq} = R^1024

2. Concatenate: [gamma(x); z] -> R^1280

3. MLP:
   Layer 1: Linear(1280, 512) + LayerNorm + SiLU
   Layer 2: Linear(512, 512)  + LayerNorm + SiLU
   Layer 3: Linear(512, 512)  + LayerNorm + SiLU
   --- skip connection: concat [gamma(x); z] -> Linear(1280+512, 512) ---
   Layer 4: Linear(512, 512)  + LayerNorm + SiLU
   Layer 5: Linear(512, 512)  + LayerNorm + SiLU
   Layer 6: Linear(512, 1)    -> signed distance scalar

4. Eikonal regularization (enforced via loss, not architecture):
   ||grad_x f_theta||_2 = 1
```

**Frequency bandwidth sigma** controls resolution:
- sigma = 1.0: smooth blobs (low frequency)
- sigma = 10.0: sharp detailed boundaries (high frequency)
- Can be learned per-volume or set as hyperparameter

**Gradient flow:** Clean. Standard MLP with skip connection.

### 3.2 Volume Embedding Layer

Converts input tokens to VolumeDescriptors.

```
Input: token sequence [t_1, ..., t_L]

1. Token embedding:
   e_i = Embed(t_i)                          R^d_model (d_model = 768)

2. Contextual encoding (4-layer transformer):
   h_1, ..., h_L = TransformerEncoder(e_1, ..., e_L)

3. Volume projection (per token):
   z_i      = Linear(h_i)                    R^d_latent
   center_i = Linear(h_i)                    R^n
   scale_i  = Softplus(Linear(h_i))          R^n_+
   orient_i = Linear(h_i)                    R^{n(n-1)/2}
   topo_i   = Softplus(Linear(h_i))          R^{k_betti}_+
```

Each token now points to a volume in the ambient space.

**Gradient flow:** Clean. Standard transformer + linear projections.

### 3.3 Clifford Interaction

Computes pairwise geometric relationships between volumes using sparse
Clifford algebra.

```
Input: VolumeDescriptors V_i, V_j

Step 1 — Boundary sampling (per volume, cached per block):
   Sample K=64 points near boundary using soft projection:

   x_0 ~ N(center_i, diag(scale_i^2))           # initial samples
   x_k+1 = x_k - f(x_k, z_i) * grad_x f(x_k, z_i) / ||grad_x f||^2   # project to boundary

   3-5 iterations. Gradient via implicit function theorem (not unrolling):
   dx*/dz = -(df/dx)^{-1} * (df/dz)    at converged x*

Step 2 — Soft blade extraction (avoid SVD):
   Instead of SVD, use learned subspace projection:

   P = probe_points - mean(probe_points)          # [K, n] centered
   For each target grade g in 1..k_max:
     W_g = Linear_g(z_i)                          # [n, g] learned subspace basis
     blade_g = QR_orthogonalize(W_g)              # stable, differentiable
     weight_g = grade_wts_i[g]

Step 3 — Geometric product (sparse):
   For each pair of blades (B_a from V_i, B_b from V_j):
     G_ab = clifford_product(B_a, B_b)            # bilinear, differentiable
     Decompose G_ab by grade: {<G>_0, <G>_2, <G>_4, ...}

Step 4 — Interaction features:
   phi_ij = MLP([
     grade_0_components,                           # scalar overlap
     grade_2_components,                           # plane of interaction
     ||center_i - center_j||,                      # distance
     cosine(orient_i, orient_j)                    # alignment
   ])
   Output: R^256
```

**Gradient flow:** Clean after fixes. QR replaces SVD (stable gradients).
Implicit function theorem replaces unrolling (exact gradients, one solve).

### 3.4 Sheaf Diffusion

Message passing where each edge gets its own linear map, not a shared attention
weight. This naturally encodes asymmetric relations (containment is not symmetric).

```
Input: VolumeDescriptors {V_i}, interaction features {phi_ij}

Step 1 — Build graph:
   Edges = top-K nearest neighbors by ||center_i - center_j|| / max(scale_i, scale_j)
   K = K_neighbors = 8

Step 2 — Edge-conditioned restriction maps:
   For each edge (i,j):
     F_{i<-ij} = Linear_left(phi_ij)              # [d_stalk, d_stalk]
     F_{j<-ij} = Linear_right(phi_ij)             # [d_stalk, d_stalk]

   These maps encode HOW the volumes relate along this edge.
   Asymmetric: F_{i<-ij} != F_{j<-ij} in general.

Step 3 — Sheaf Laplacian diffusion (T_sheaf steps):
   For t = 1..T_sheaf:
     For each volume i:
       delta_i = sum_{j in N(i)} F_{i<-ij}^T @ (F_{i<-ij} @ z_i - F_{j<-ij} @ z_j)
       z_i = z_i - alpha * delta_i + MLP_update([z_i; delta_i])

     alpha is a learned scalar step size.

Step 4 — Update VolumeDescriptors with new z_i values.
```

**Why not standard attention?**
- Attention: single scalar affinity per pair -> oversmooths
- Sheaf: full linear map per edge -> preserves heterogeneous relations
- Proven to avoid oversmoothing in deep GNNs

**Gradient flow:** Clean. Linear maps and MLPs throughout.

### 3.5 Set Operations

Differentiable CSG operations on volumes, with learned residual corrections.

```
INTERSECTION(V_i, V_j) -> V_ij:
   f_intersect(x) = smooth_max(f(x,z_i), f(x,z_j)) + f(x, z_residual)

   smooth_max(a,b) = (1/beta) * log(exp(beta*a) + exp(beta*b))
   z_residual = MLP([z_i; z_j; phi_ij])

   The residual captures emergence: "cat" intersect "evil" is more than
   geometric intersection — it is a new concept with its own structure.

UNION(V_i, V_j) -> V_ij:
   f_union(x) = smooth_min(f(x,z_i), f(x,z_j)) + f(x, z_residual)

   smooth_min(a,b) = -(1/beta) * log(exp(-beta*a) + exp(-beta*b))

COMPLEMENT(V_i) -> V_i':
   f_complement(x) = -f(x, z_i)

CONTAINMENT(V_i subset V_j) -> scalar in [0,1]:
   Sample from fixed distribution, reweight with soft indicator:

   x_m ~ N(center_i, diag(scale_i^2))            # M=256 samples
   w_m  = sigma(-beta * f(x_m, z_i))             # soft "inside V_i" weight
   c_m  = sigma(-beta * f(x_m, z_j))             # soft "inside V_j" indicator

   containment = sum(w_m * c_m) / sum(w_m)

   No rejection sampling. Fully differentiable via reparameterization.
```

**Gradient flow:** Clean. Smooth approximations everywhere. Beta controls
sharpness vs smoothness tradeoff.

### 3.6 Transcendence Layer

The core cycle: continuous -> discrete -> fibers -> bundle -> new continuous.
This is the most novel component.

```
STAGE 1: Continuous -> Discrete (Persistent Homology)

   Input: Volume V_i with implicit function f(., z_i)

   1. Sample cubical grid in local frame:
      Grid of N_sample points in [-3, 3]^n (within 3 scale units)
      For n=16 a full grid is intractable, so use:
      - Random sparse grid: 1024 points from Sobol sequence (low-discrepancy)

   2. Evaluate f on grid:
      vals = f_theta(grid_points, z_i)            # [N_sample]

   3. Sublevel set persistent homology:
      Sort grid points by f-value, build filtration.
      Track connected components (H0), loops (H1), voids (H2) up to H_{k_betti-1}.

      Output: persistence diagram PD_i = {(birth_k, death_k, dim_k)}

   4. Vectorize via persistence images (spreads gradient):
      For each homology dimension d:
        PI_d = sum_k N(birth_k, death_k, sigma_PI) * (death_k - birth_k)

      Gaussian kernel sigma_PI spreads gradient from critical points to neighbors.

      pi_i = flatten([PI_0, PI_1, ..., PI_{k_betti-1}])    # R^d_persist = R^128

   Gradient: Sparse but smoothed via persistence images.
   Birth/death times are piecewise-linear in f-values, which are differentiable in z.

STAGE 2: Discrete -> Fibers

   1. Identify top-P most persistent features (largest death - birth):
      features = top_P(PD_i, P=8)

   2. Fiber descriptor per feature:
      fiber_k = MLP_fiber([birth_k, death_k, dim_k, pi_i])    # R^d_fiber = R^64

   3. Fiber space of volume:
      Fiber(V_i) = {fiber_1, ..., fiber_P}                     # [P, d_fiber]

   Gradient: Clean. MLP on differentiable inputs.

STAGE 3: Fibers -> Bundle

   1. For each edge (i,j) in the sheaf graph, define transition function:
      g_ij = MLP_transition(phi_ij)               # [d_fiber, d_fiber] matrix

      g_ij maps Fiber(V_i) -> Fiber(V_j)

   2. Cocycle consistency (soft constraint via loss):
      For each triangle (i,j,k):
        L_cocycle += ||g_ij @ g_jk @ g_ki - I||_F^2

   Gradient: Clean. Matrix products and Frobenius norm.

STAGE 4: Bundle -> New Continuous Volume (Transcendence)

   1. Aggregate across bundle:
      For each volume i:
        transported_fibers = [g_ji @ Fiber(V_j) for j in N(i)]
        bundle_repr_i = attention_pool([Fiber(V_i)] + transported_fibers)

      Global:
        bundle_global = attention_pool(bundle_repr_i for all i)

   2. Synthesize new volume:
      z_new = z_old + MLP_transcend(bundle_global)     # RESIDUAL connection

      New VolumeDescriptor inherits center/scale/orient from attention-weighted
      combination of input volumes, plus learned corrections.

   3. The new volume enters the next cycle (or readout).

   Gradient: Clean. Residual connection is critical for deep transcendence stacks.
```

**Curriculum training for transcendence depth:**
- Phase 1: Train with N_cycles = 1
- Phase 2: Add cycle 2, initialize new parameters, fine-tune
- Phase 3: Add cycle 3
- This avoids vanishing gradients from deep computational graphs at init.

### 3.7 Volume Readout Layer

Converts final VolumeDescriptors back to outputs.

```
For next-volume prediction (core training objective):
   Given V_1..V_t, predict V_{t+1}

   z_pred = TransformerDecoder(query=learned_token, kv=[z_1..z_t])
   -> VolumeDescriptor for predicted next volume

   Loss: distance between predicted and true volume (see Section 4)

For text generation:
   query_t = TransformerDecoder(previous_tokens)
   context_t = cross_attention(query_t, [z_1..z_M])
   p(token_t) = softmax(Linear(context_t))

For containment queries ("is X a Y?"):
   Direct: containment(V_X, V_Y) -> [0,1]
```

---

## 4. Loss Functions

### 4.1 Primary: Compression-Prediction Loss (Truth)

The core axiom: truth = compression fidelity for prediction.

```
L_predict = E_{sequences} [
  d(V_pred, V_true)
]

where d(V_a, V_b) =
    lambda_f  * E_x [|f(x, z_a) - f(x, z_b)|^2]           # function-space distance
  + lambda_t  * W_2(PD(V_a), PD(V_b))                      # topological distance (Wasserstein)
  + lambda_g  * (||center_a - center_b||^2                  # geometric distance
               + ||log(scale_a) - log(scale_b)||^2)
```

### 4.2 Eikonal Regularization (Valid SDF)

```
L_eikonal = E_{x} [(||grad_x f_theta(x, z)||_2 - 1)^2]
```

Sampled at random points in the ambient space, not just near boundaries.

### 4.3 Set Consistency

```
L_set = E_{V_i, V_j} [
    (1 - containment(V_i ∩ V_j, V_i))^2                     # intersection inside parent
  + (1 - containment(V_i, V_i ∪ V_j))^2                     # parent inside union
  + (measure(V_i) + measure(V_j)                             # inclusion-exclusion
     - measure(V_i ∪ V_j) - measure(V_i ∩ V_j))^2
]

measure(V) = E_{x ~ uniform} [sigma(-beta * f(x, z))]       # soft volume
```

### 4.4 Topological Regularization

```
L_topo = E_{V_i} [||betti(PD(V_i)) - topo_sig_i||^2]

betti_d(PD) = sum_{(b,d,dim) in PD, dim=d} sigma(alpha * (death - birth))
```

Soft Betti numbers — differentiable count of features with sufficient persistence.

### 4.5 Cocycle Consistency

```
L_cocycle = sum_{triangles (i,j,k)} ||g_ij @ g_jk @ g_ki - I||_F^2
```

### 4.6 Total Loss

```
L = L_predict
  + 1.0  * L_eikonal
  + 0.5  * L_set
  + 0.1  * L_topo
  + 0.5  * L_cocycle
```

Weights tuned via validation performance. L_topo is kept low because persistent
homology gradients are sparse — too much weight causes instability.

---

## 5. Computational Budget

### Per-forward-pass cost (batch B=32, sequence L=64)

| Component                | FLOPs                    | Notes                          |
|--------------------------|--------------------------|--------------------------------|
| Volume Embedding         | ~10^8                    | Small transformer              |
| Implicit Decoder (all)   | ~10^9                    | Bottleneck: L*N_sample evals   |
| Clifford Interaction     | ~10^8                    | Sparse, grade-capped           |
| Sheaf Diffusion          | ~10^8                    | Sparse graph, T_sheaf steps    |
| Persistent Homology      | ~10^7                    | N_sample * log(N_sample) per V |
| Transcendence            | ~10^7                    | MLPs on fiber descriptors      |
| **Total**                | **~2 * 10^9**            | Comparable to small transformer|

**Memory:** ~4GB for batch of 32 at n=16, d_latent=256, N_sample=1024.

### Scaling with ambient dimension n

| n   | Orient params | Decoder input | Clifford storage | Status     |
|-----|---------------|---------------|------------------|------------|
| 8   | 28            | 1024+256      | 512 floats       | Easy       |
| 16  | 120           | 1024+256      | 1024 floats      | Default    |
| 32  | 496           | 1024+256      | 2048 floats      | Feasible   |
| 64  | 2016          | 1024+256      | 4096 floats      | Large      |
| 128 | 8128          | 1024+256      | 8192 floats      | Expensive  |

Decoder cost is independent of n (random Fourier features have fixed output dim).
Clifford and orientation scale polynomially, not exponentially.

---

## 6. Implementation Plan

### Phase 1 — Foundation (core primitives)

```
string_theory/
  core/
    volume_descriptor.py        # VolumeDescriptor dataclass + coordinate transforms
    implicit_decoder.py         # Shared decoder with RFF + skip connection
    clifford_sparse.py          # Sparse blade representation + geometric product
  tests/
    test_decoder.py             # Reconstruct known shapes (sphere, torus, cube)
    test_clifford.py            # Verify product identities
```

Validation: reconstruct random CSG shapes in R^16 from latent codes.

### Phase 2 — Interaction (relational structure)

```
  layers/
    clifford_interaction.py     # Boundary sampling + blade extraction + features
    sheaf_diffusion.py          # Edge-conditioned diffusion
    set_operations.py           # Smooth CSG + containment scoring
  tests/
    test_sheaf.py               # Verify no oversmoothing after 100 layers
    test_containment.py         # Verify gradients flow through containment
```

Validation: embed a knowledge graph (e.g., WordNet subset) as volumes such that
hypernym = containment. Compare against Poincare embeddings.

### Phase 3 — Transcendence (the cycle)

```
  layers/
    persistent_homology.py      # Sublevel filtration + persistence images
    transcendence.py            # Full cycle: homology -> fibers -> bundle -> volume
  tests/
    test_homology.py            # Verify gradients through persistence
    test_transcendence.py       # Verify cycle produces meaningful new volumes
```

Validation: given volumes for "cat", "is", "animal", verify the transcendence
of the sentence "cat is animal" produces a volume consistent with containment.

### Phase 4 — Full system

```
  layers/
    volume_embedding.py         # Tokens -> VolumeDescriptors
    volume_readout.py           # VolumeDescriptors -> outputs
  model.py                      # Full VolumeNet assembly
  train.py                      # Training loop with curriculum
  tests/
    test_full.py                # End-to-end gradient flow test
```

Validation: train on a language modeling task, compare perplexity against
a transformer baseline of similar FLOPs. Inspect learned volumes for
semantic structure (containment, intersection, topology).

---

## 7. Key Design Decisions Summary

| Decision                              | Choice                    | Why                                                  |
|---------------------------------------|---------------------------|------------------------------------------------------|
| Volume representation                 | Neural SDF (implicit)     | Arbitrary shapes, differentiable, set ops natural     |
| Algebraic structure                   | Sparse Clifford           | Rich geometry without exponential cost                |
| Relational structure                  | Sheaf diffusion           | Heterogeneous relations, no oversmoothing             |
| Topology extraction                   | Persistent homology       | Principled continuous->discrete, differentiable       |
| Gradient through boundary sampling    | Implicit function theorem | Exact, stable, no unrolling                           |
| Gradient through blade extraction     | Learned subspace + QR     | Avoids SVD instability                                |
| Gradient through topology             | Persistence images        | Spreads sparse gradient via Gaussian kernel           |
| Gradient through containment          | Fixed sampling + reweight | Avoids non-differentiable rejection sampling          |
| Gradient through deep transcendence   | Residual + curriculum     | Skip connections prevent vanishing, curriculum trains |
| Ambient dimension                     | n=16 default              | Rich enough for structure, tractable for training     |

---

## 8. What This Architecture Encodes

The architecture is a direct implementation of the string theory framework:

| Framework concept                     | Architecture component              |
|---------------------------------------|-------------------------------------|
| Words are pointers to volumes         | Volume Embedding Layer              |
| "X is Y" = set containment           | Containment operation               |
| Nouns/adjectives = fiber (the what)   | VolumeDescriptor shape (z, topo)    |
| Verbs = dynamics (how it changes)     | Sheaf diffusion updates over steps  |
| Prepositions = base space             | center, scale, orient in descriptor |
| Meaning = valid topological structure | Topological regularization loss     |
| Truth = compression for prediction    | Compression-prediction loss         |
| Negation = uncovered space            | Complement operation                |
| Sentence = proof in topological space | Forward pass through full pipeline  |
| Transcendence cycle (fractal)         | Transcendence Layer (repeatable)    |
| "Makes sense" function               | Set consistency + cocycle losses    |
| Consumed shared element               | Clifford product grade-0 component  |
