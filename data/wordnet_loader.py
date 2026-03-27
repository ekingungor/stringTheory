"""
WordNet data loader for Option B training.

Extracts hypernym (is-a) relationships from WordNet and creates
training pairs: (child, parent, label) where label=1 for true
hypernym pairs and label=0 for negative samples.
"""

import random
import torch
from torch.utils.data import Dataset, DataLoader
from config import VolumeNetConfig

try:
    from nltk.corpus import wordnet as wn
except ImportError:
    wn = None


def ensure_wordnet():
    """Download WordNet data if needed."""
    import nltk
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)


def build_concept_graph(max_concepts: int = 2000):
    """Extract a subset of WordNet hypernym relationships.

    Returns:
        concepts: list of synset names
        concept_to_id: dict mapping name -> integer id
        positive_pairs: list of (child_id, parent_id) for true hypernyms
    """
    ensure_wordnet()

    # Start from common root nouns and BFS outward
    roots = list(wn.all_synsets('n'))
    random.seed(42)
    random.shuffle(roots)

    visited = set()
    concepts = []
    concept_to_id = {}
    positive_pairs = []

    queue = [wn.synset('entity.n.01')]
    visited.add(queue[0])
    concepts.append(queue[0].name())
    concept_to_id[queue[0].name()] = 0

    while queue and len(concepts) < max_concepts:
        parent = queue.pop(0)
        parent_id = concept_to_id[parent.name()]

        for child in parent.hyponyms():
            if child not in visited and len(concepts) < max_concepts:
                visited.add(child)
                child_id = len(concepts)
                concepts.append(child.name())
                concept_to_id[child.name()] = child_id
                positive_pairs.append((child_id, parent_id))
                queue.append(child)

    # Also add transitive hypernyms (grandparent, etc.) up to depth 3
    transitive_pairs = set()
    for child_id, parent_id in positive_pairs:
        transitive_pairs.add((child_id, parent_id))
        # Find parent's parent
        parent_name = concepts[parent_id]
        parent_syn = wn.synset(parent_name)
        for grandparent in parent_syn.hypernyms():
            if grandparent.name() in concept_to_id:
                gp_id = concept_to_id[grandparent.name()]
                transitive_pairs.add((child_id, gp_id))

    print(f"Built graph: {len(concepts)} concepts, "
          f"{len(positive_pairs)} direct pairs, "
          f"{len(transitive_pairs)} total pairs (with transitive)")

    return concepts, concept_to_id, list(transitive_pairs)


class HypernymDataset(Dataset):
    """Dataset of (child, parent, label) triples for containment training.

    Positive pairs come from WordNet hypernyms.
    Negative pairs are randomly sampled non-hypernym pairs.
    """

    def __init__(self, positive_pairs, n_concepts, neg_ratio=3):
        self.n_concepts = n_concepts
        self.neg_ratio = neg_ratio
        self.positive_set = set(map(tuple, positive_pairs))
        self.positive_pairs = positive_pairs

        # Pre-generate negatives
        self._build_samples()

    def _build_samples(self):
        self.samples = []

        # Positives
        for child, parent in self.positive_pairs:
            self.samples.append((child, parent, 1.0))

        # Negatives: random pairs that are NOT in positive set
        n_neg = len(self.positive_pairs) * self.neg_ratio
        neg_count = 0
        while neg_count < n_neg:
            a = random.randint(0, self.n_concepts - 1)
            b = random.randint(0, self.n_concepts - 1)
            if a != b and (a, b) not in self.positive_set:
                self.samples.append((a, b, 0.0))
                neg_count += 1

        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        child, parent, label = self.samples[idx]
        return (
            torch.tensor(child, dtype=torch.long),
            torch.tensor(parent, dtype=torch.long),
            torch.tensor(label, dtype=torch.float32),
        )


def create_dataloaders(cfg: VolumeNetConfig):
    """Create train and validation dataloaders.

    Returns:
        train_loader, val_loader, n_concepts, concepts (name list)
    """
    concepts, concept_to_id, positive_pairs = build_concept_graph(cfg.n_wordnet_concepts)
    n_concepts = len(concepts)

    # Split
    random.seed(42)
    random.shuffle(positive_pairs)
    split = int(len(positive_pairs) * cfg.train_split)
    train_pairs = positive_pairs[:split]
    val_pairs = positive_pairs[split:]

    train_dataset = HypernymDataset(train_pairs, n_concepts, neg_ratio=3)
    val_dataset = HypernymDataset(val_pairs, n_concepts, neg_ratio=3)

    train_loader = DataLoader(
        train_dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.batch_size, shuffle=False, drop_last=False
    )

    print(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    return train_loader, val_loader, n_concepts, concepts
