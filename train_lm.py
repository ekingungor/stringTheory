"""
Train VolumeNet as a language model (Option A).

Uses subword tokenization (BPE via tiktoken) with a reduced vocabulary
containing only tokens that appear in the training data.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import tiktoken
from config import VolumeNetConfig
from models.volume_net_lm import VolumeNetLM


# --- Corpus ---

CORPUS = """
The cat sat on the mat. The dog chased the cat across the yard. The cat climbed
a tree to escape from the dog. The dog waited below the tree.

A man walked into a quiet room. He sat down and opened a book. The book was about
the history of language. Language connects people across time and space.

The sun rose over the mountain. The sky turned from dark to blue. Birds began to
sing in the forest. The forest was full of tall trees and green moss.

Every animal is a living thing. Every dog is an animal. Every cat is an animal.
A dog is not a cat. A cat is not a dog. But both dogs and cats are animals.
All animals need food and water to survive.

The river flows through the valley between two mountains. The water is cold and
clear. Fish swim in the river. Birds fly above the river. The river flows to the
sea. The sea is vast and deep.

Knowledge is power. Wisdom comes from experience and reflection. Understanding
requires careful thought. A wise person learns from mistakes. Knowledge without
wisdom is dangerous.

The tree grows in the forest. The forest is full of trees. Trees need water and
sunlight to grow. Leaves turn sunlight into energy. Roots draw water from the
ground. The cycle of growth continues.

A bird can fly through the sky. A fish can swim through the water. A dog can run
across the ground. Each animal has its own way of moving through the world.

The world is large and complex. The universe is even larger. Everything in the
universe is connected. Stars are born and die. Planets orbit around stars. Life
exists on at least one planet.

Time passes and things change. Nothing stays the same forever. Change is the only
constant. The past cannot be changed. The future is not yet written. Only the
present moment exists.

Words point to meanings. Sentences tell stories. Stories create understanding.
Understanding builds knowledge. Knowledge shapes the world. The world gives rise
to new words. And so the cycle continues.

A theory is a story about how things work. A good theory predicts what will
happen next. Science tests theories against reality. When a theory fails, we
build a better one. Truth is what survives the test of prediction.

The mind thinks in patterns. Patterns repeat across scales. Small patterns
combine into larger patterns. Language is a pattern. Thought is a pattern.
The universe itself may be a pattern.

Every sentence is a path through meaning. Every word is a point on that path.
Grammar is the map that connects the points. Without grammar, words are just
noise. With grammar, words become meaning.

The human brain contains billions of neurons. Each neuron connects to thousands
of others. These connections form networks. Networks process information.
Information becomes thought. Thought becomes action. Action changes the world.

Mathematics is the language of nature. Numbers describe quantities. Equations
describe relationships. Geometry describes shapes. Topology describes connections.
All of mathematics is connected.

A set contains elements. A subset is contained within a set. Two sets can
intersect or be disjoint. The union of two sets contains all elements from both.
Set theory is the foundation of mathematics.

Space has dimensions. A line is one dimensional. A plane is two dimensional.
A cube is three dimensional. Time adds another dimension. There may be dimensions
we cannot perceive.
"""


class SubwordTokenizer:
    """Wraps tiktoken with a reduced vocabulary for our corpus."""

    def __init__(self, text: str, max_vocab: int = 2000):
        self.base_enc = tiktoken.get_encoding('cl100k_base')

        # Encode entire corpus to find which tokens appear
        all_tokens = self.base_enc.encode(text)
        unique_tokens = sorted(set(all_tokens))

        # Create compact mapping: base_token_id -> compact_id
        self.base_to_compact = {t: i + 1 for i, t in enumerate(unique_tokens)}
        self.compact_to_base = {i + 1: t for i, t in enumerate(unique_tokens)}

        # Reserve 0 for padding
        self.base_to_compact[0] = 0
        self.compact_to_base[0] = 0

        self.vocab_size = len(unique_tokens) + 1  # +1 for padding
        print(f"Subword vocab: {self.vocab_size} tokens "
              f"(reduced from {self.base_enc.n_vocab})")

    def encode(self, text: str) -> list[int]:
        base_tokens = self.base_enc.encode(text)
        return [self.base_to_compact.get(t, 0) for t in base_tokens]

    def decode(self, ids: list[int]) -> str:
        base_tokens = [self.compact_to_base.get(i, 0) for i in ids]
        return self.base_enc.decode(base_tokens)


class SubwordDataset(Dataset):
    """Subword-level dataset for language modeling."""

    def __init__(self, token_ids: list[int], seq_len: int = 32):
        self.seq_len = seq_len
        self.data = torch.tensor(token_ids, dtype=torch.long)

    def __len__(self):
        return max(0, len(self.data) - self.seq_len - 1)

    def __getitem__(self, idx):
        return self.data[idx:idx + self.seq_len + 1]


def train_epoch(model, loader, optimizer, device, epoch):
    model.train()
    total_loss = 0
    n = 0

    for batch in tqdm(loader, desc=f"Epoch {epoch}", leave=False):
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = model.loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        n += 1

    return total_loss / n


@torch.no_grad()
def generate(model, tokenizer, prompt, device, max_len=50, temperature=0.8):
    """Generate text from a prompt."""
    model.eval()
    ids = tokenizer.encode(prompt)
    ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    for _ in range(max_len):
        logits = model(ids)
        next_logits = logits[0, -1, :] / temperature
        probs = torch.softmax(next_logits, dim=0)
        next_id = torch.multinomial(probs, 1)
        ids = torch.cat([ids, next_id.unsqueeze(0)], dim=1)

        # Stop at period
        text = tokenizer.decode([next_id.item()])
        if '.' in text:
            break

    return tokenizer.decode(ids[0].tolist())


def main():
    cfg = VolumeNetConfig()

    # Repeat corpus for more data
    text = CORPUS * 10

    # Build subword tokenizer
    tokenizer = SubwordTokenizer(text)
    token_ids = tokenizer.encode(text)

    seq_len = 32
    dataset = SubwordDataset(token_ids, seq_len=seq_len)
    loader = DataLoader(dataset, batch_size=8, shuffle=True, drop_last=True)

    print(f"Dataset: {len(dataset)} sequences of length {seq_len}")
    print(f"Device: {cfg.device}")

    model = VolumeNetLM(tokenizer.vocab_size, cfg).to(cfg.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)

    n_epochs = 3
    for epoch in range(1, n_epochs + 1):
        loss = train_epoch(model, loader, optimizer, cfg.device, epoch)
        perp = torch.exp(torch.tensor(loss)).item()
        print(f"Epoch {epoch} | loss={loss:.4f} | perplexity={perp:.1f}")

        sample = generate(model, tokenizer, "The cat ", cfg.device)
        print(f"  Sample: {sample}")

    # Save
    torch.save({
        'model': model.state_dict(),
        'vocab_size': tokenizer.vocab_size,
    }, 'lm_model.pt')
    print("\nSaved to lm_model.pt")


if __name__ == '__main__':
    main()
