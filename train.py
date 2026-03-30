"""
VolumeNet training loop — Option B: relationship-supervised.

Trains volumes such that WordNet hypernym relationships
correspond to volumetric containment.
"""

import torch
import torch.nn.functional as F
from tqdm import tqdm
from config import VolumeNetConfig
from models.volume_net import VolumeNet
from data.wordnet_loader import create_dataloaders


def train_epoch(model, loader, optimizer, cfg, epoch):
    model.train()
    total_loss = 0
    total_cont_loss = 0
    total_eik_loss = 0
    n_batches = 0

    for child_ids, parent_ids, labels in tqdm(loader, desc=f"Epoch {epoch}", leave=False):
        child_ids = child_ids.to(cfg.device)
        parent_ids = parent_ids.to(cfg.device)
        labels = labels.to(cfg.device)

        optimizer.zero_grad()

        # Containment scores
        scores = model(child_ids, parent_ids)

        # Binary cross-entropy: score should match label
        cont_loss = F.binary_cross_entropy(
            scores.clamp(1e-6, 1 - 1e-6), labels
        )

        # Eikonal regularization on involved concepts
        all_ids = torch.unique(torch.cat([child_ids, parent_ids]))
        eik_loss = model.eikonal_loss(all_ids)

        loss = cfg.w_containment * cont_loss + cfg.w_eikonal * eik_loss

        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()
        total_cont_loss += cont_loss.item()
        total_eik_loss += eik_loss.item()
        n_batches += 1

    return {
        'loss': total_loss / n_batches,
        'containment_loss': total_cont_loss / n_batches,
        'eikonal_loss': total_eik_loss / n_batches,
    }


@torch.no_grad()
def validate(model, loader, cfg):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    for child_ids, parent_ids, labels in loader:
        child_ids = child_ids.to(cfg.device)
        parent_ids = parent_ids.to(cfg.device)
        labels = labels.to(cfg.device)

        scores = model.containment(child_ids, parent_ids, use_interaction=False)

        loss = F.binary_cross_entropy(
            scores.clamp(1e-6, 1 - 1e-6), labels
        )
        total_loss += loss.item()

        # Accuracy: threshold at 0.5
        preds = (scores > 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.shape[0]

    return {
        'val_loss': total_loss / max(len(loader), 1),
        'val_accuracy': correct / max(total, 1),
    }


def inspect_volumes(model, concepts, cfg):
    """Print some learned volume properties for inspection."""
    print("\n--- Volume Inspection ---")

    # Check a few known hypernym pairs
    test_cases = [
        ('dog.n.01', 'animal.n.01', True),
        ('cat.n.01', 'animal.n.01', True),
        ('car.n.01', 'vehicle.n.01', True),
        ('dog.n.01', 'vehicle.n.01', False),
    ]

    concept_to_id = {name: i for i, name in enumerate(concepts)}

    for child_name, parent_name, expected in test_cases:
        if child_name in concept_to_id and parent_name in concept_to_id:
            child_id = torch.tensor([concept_to_id[child_name]], device=cfg.device)
            parent_id = torch.tensor([concept_to_id[parent_name]], device=cfg.device)

            with torch.no_grad():
                score = model.containment(child_id, parent_id, use_interaction=False)

            status = "correct" if (score.item() > 0.5) == expected else "WRONG"
            print(f"  {child_name} in {parent_name}: "
                  f"{score.item():.3f} (expected {'yes' if expected else 'no'}) [{status}]")

    # Print scale stats
    scales = model.volumes.scale().detach().cpu()
    print(f"\n  Scale stats: mean={scales.mean():.3f}, "
          f"std={scales.std():.3f}, "
          f"min={scales.min():.3f}, max={scales.max():.3f}")


def main():
    cfg = VolumeNetConfig()
    print(f"Config: n_ambient={cfg.n_ambient}, d_latent={cfg.d_latent}, "
          f"device={cfg.device}")
    print(f"Decoder: width={cfg.decoder_width}, depth={cfg.decoder_depth}")

    # Data
    print("\nLoading WordNet...")
    train_loader, val_loader, n_concepts, concepts = create_dataloaders(cfg)

    # Model
    print(f"\nBuilding VolumeNet with {n_concepts} concept volumes...")
    model = VolumeNet(n_concepts, cfg).to(cfg.device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params:,}")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.n_epochs, eta_min=cfg.lr * 0.01
    )

    # Training loop
    best_val_acc = 0
    print("\nStarting training...\n")

    for epoch in range(1, cfg.n_epochs + 1):
        train_metrics = train_epoch(model, train_loader, optimizer, cfg, epoch)
        val_metrics = validate(model, val_loader, cfg)
        scheduler.step()

        print(f"Epoch {epoch:3d} | "
              f"loss={train_metrics['loss']:.4f} "
              f"cont={train_metrics['containment_loss']:.4f} "
              f"eik={train_metrics['eikonal_loss']:.4f} | "
              f"val_loss={val_metrics['val_loss']:.4f} "
              f"val_acc={val_metrics['val_accuracy']:.3f}")

        if val_metrics['val_accuracy'] > best_val_acc:
            best_val_acc = val_metrics['val_accuracy']
            torch.save(model.state_dict(), 'best_model.pt')

        if epoch % 10 == 0:
            inspect_volumes(model, concepts, cfg)

    print(f"\nBest validation accuracy: {best_val_acc:.3f}")
    print("Model saved to best_model.pt")


if __name__ == '__main__':
    main()
