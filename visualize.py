"""
Visualize learned volumes by taking 2D slices through R^n.

Since the ambient space is 8D, we slice through the center of each
volume along the first 2 dimensions and show the SDF contours.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from config import VolumeNetConfig
from models.volume_net import VolumeNet
from data.wordnet_loader import build_concept_graph


def slice_volume(model, concept_id, cfg, dim_x=0, dim_y=1, resolution=100, extent=3.0):
    """Take a 2D slice through a volume at its center.

    Fixes all dimensions to the volume's center except dim_x and dim_y,
    which vary over a grid.

    Returns:
        xx, yy: meshgrid coordinates
        sdf: signed distance values on the grid
    """
    model.eval()
    with torch.no_grad():
        idx = torch.tensor([concept_id], device=cfg.device)
        center = model.volumes.get_center(idx).squeeze(0)  # [n]
        scale = model.volumes.scale(idx).squeeze(0)          # [n]
        z = model.volumes.get_latent(idx)                     # [1, d_latent]

        # Create grid
        sx = scale[dim_x].item()
        sy = scale[dim_y].item()
        cx = center[dim_x].item()
        cy = center[dim_y].item()

        xs = np.linspace(cx - extent * sx, cx + extent * sx, resolution)
        ys = np.linspace(cy - extent * sy, cy + extent * sy, resolution)
        xx, yy = np.meshgrid(xs, ys)

        # Build query points: all at center, except dim_x and dim_y
        N = resolution * resolution
        points = center.unsqueeze(0).expand(N, -1).clone()  # [N, n]
        points[:, dim_x] = torch.tensor(xx.flatten(), device=cfg.device, dtype=torch.float32)
        points[:, dim_y] = torch.tensor(yy.flatten(), device=cfg.device, dtype=torch.float32)

        # Evaluate SDF
        z_expanded = z.expand(N, -1)  # [N, d_latent]
        sdf = model.decoder(points, z_expanded)  # [N]
        sdf = sdf.cpu().numpy().reshape(resolution, resolution)

    return xx, yy, sdf


def plot_volumes(model, concept_ids, concept_names, cfg, title="Volume Slices"):
    """Plot 2D slices of multiple volumes overlaid."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    colors = plt.cm.Set1(np.linspace(0, 1, len(concept_ids)))

    # Plot 1: Individual volume slices
    ax = axes[0]
    for i, (cid, name) in enumerate(zip(concept_ids, concept_names)):
        xx, yy, sdf = slice_volume(model, cid, cfg)
        # Contour at f=0 (boundary)
        ax.contour(xx, yy, sdf, levels=[0], colors=[colors[i]], linewidths=2)
        # Fill where f < 0 (inside)
        ax.contourf(xx, yy, sdf, levels=[-100, 0], colors=[(*colors[i][:3], 0.15)])
    ax.set_title("Volume boundaries (2D slice, dims 0-1)")
    ax.legend([plt.Line2D([0], [0], color=c) for c in colors[:len(concept_names)]],
              concept_names, loc='upper right', fontsize=8)
    ax.set_xlabel("dim 0")
    ax.set_ylabel("dim 1")
    ax.set_aspect('equal')

    # Plot 2: Different slice (dims 2-3)
    ax = axes[1]
    for i, (cid, name) in enumerate(zip(concept_ids, concept_names)):
        xx, yy, sdf = slice_volume(model, cid, cfg, dim_x=2, dim_y=3)
        ax.contour(xx, yy, sdf, levels=[0], colors=[colors[i]], linewidths=2)
        ax.contourf(xx, yy, sdf, levels=[-100, 0], colors=[(*colors[i][:3], 0.15)])
    ax.set_title("Volume boundaries (2D slice, dims 2-3)")
    ax.set_xlabel("dim 2")
    ax.set_ylabel("dim 3")
    ax.set_aspect('equal')

    # Plot 3: Containment heatmap
    ax = axes[2]
    n = len(concept_ids)
    containment_matrix = np.zeros((n, n))
    model.eval()
    with torch.no_grad():
        for i, ci in enumerate(concept_ids):
            for j, cj in enumerate(concept_ids):
                child = torch.tensor([ci], device=cfg.device)
                parent = torch.tensor([cj], device=cfg.device)
                score = model.containment(child, parent, use_interaction=False)
                containment_matrix[i, j] = score.item()

    im = ax.imshow(containment_matrix, cmap='YlOrRd', vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    short_names = [name.split('.')[0] for name in concept_names]
    ax.set_xticklabels(short_names, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_title("Containment scores\n(row inside col)")
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Add values to heatmap
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f'{containment_matrix[i,j]:.2f}',
                    ha='center', va='center', fontsize=6,
                    color='white' if containment_matrix[i,j] > 0.5 else 'black')

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('volumes.png', dpi=150, bbox_inches='tight')
    print("Saved to volumes.png")
    plt.close()


def plot_centers(model, concept_ids, concept_names, cfg):
    """Plot volume centers projected to 2D via PCA."""
    model.eval()
    with torch.no_grad():
        all_centers = model.volumes.center.detach().cpu().numpy()  # [N, n]
        all_scales = model.volumes.scale().detach().cpu().numpy()   # [N, n]

    # PCA to 2D
    from numpy.linalg import svd
    centered = all_centers - all_centers.mean(axis=0)
    U, S, Vt = svd(centered, full_matrices=False)
    proj = centered @ Vt[:2].T  # [N, 2]

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    # Plot all concepts as small dots
    ax.scatter(proj[:, 0], proj[:, 1], s=5, c='lightgray', alpha=0.5)

    # Highlight selected concepts
    colors = plt.cm.Set1(np.linspace(0, 1, len(concept_ids)))
    for i, (cid, name) in enumerate(zip(concept_ids, concept_names)):
        avg_scale = all_scales[cid].mean()
        ax.scatter(proj[cid, 0], proj[cid, 1], s=100 * avg_scale,
                   c=[colors[i]], edgecolors='black', linewidth=1, zorder=5)
        ax.annotate(name.split('.')[0], (proj[cid, 0], proj[cid, 1]),
                    fontsize=8, ha='center', va='bottom',
                    xytext=(0, 8), textcoords='offset points')

    ax.set_title("Volume centers (PCA projection)\nCircle size = average scale")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig('centers.png', dpi=150, bbox_inches='tight')
    print("Saved to centers.png")
    plt.close()


def main():
    cfg = VolumeNetConfig()
    cfg.n_wordnet_concepts = 200

    print("Loading concepts...")
    concepts, concept_to_id, _ = build_concept_graph(cfg.n_wordnet_concepts)
    n_concepts = len(concepts)

    print("Loading model...")
    model = VolumeNet(n_concepts, cfg).to(cfg.device)

    # Try to load trained weights
    try:
        model.load_state_dict(torch.load('best_model.pt', map_location=cfg.device))
        print("Loaded trained weights from best_model.pt")
    except FileNotFoundError:
        print("No trained weights found, visualizing random initialization")

    # Pick interesting concepts to visualize
    targets = ['entity.n.01', 'physical_entity.n.01', 'abstraction.n.06',
               'object.n.01', 'organism.n.01', 'animal.n.01',
               'communication.n.02', 'group.n.01']

    found_ids = []
    found_names = []
    for t in targets:
        if t in concept_to_id:
            found_ids.append(concept_to_id[t])
            found_names.append(t)

    print(f"Visualizing {len(found_ids)} concepts: {[n.split('.')[0] for n in found_names]}")

    plot_volumes(model, found_ids, found_names, cfg,
                 title="VolumeNet - Learned Concept Volumes")
    plot_centers(model, found_ids, found_names, cfg)


if __name__ == '__main__':
    main()
