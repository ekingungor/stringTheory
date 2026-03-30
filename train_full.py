"""
VolumeNet Full Training — complete architecture on real data.

Downloads WikiText-2, trains with subword tokenization (tiktoken),
saves checkpoints, generates samples.
"""

import os
import time
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import tiktoken
from config import VolumeNetConfig
from models.volume_net_full import VolumeNetFull


# --- Data ---

def download_wikitext2():
    """Download WikiText-2 if not present."""
    path = 'data/wikitext2.txt'
    if os.path.exists(path):
        with open(path, 'r') as f:
            return f.read()

    print("Downloading WikiText-2...")
    import urllib.request
    url = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt"
    try:
        urllib.request.urlretrieve(url, path)
        with open(path, 'r') as f:
            return f.read()
    except Exception:
        print("Download failed, using built-in corpus...")
        return get_builtin_corpus()


def get_builtin_corpus():
    """Fallback corpus if download fails."""
    return """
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
""" * 30  # Repeat for more data


class Tokenizer:
    """Full tiktoken vocab — dataset independent, no compact mapping."""

    def __init__(self, text=None):
        self.base = tiktoken.get_encoding('cl100k_base')
        self.vocab_size = self.base.n_vocab  # 100277

    def encode(self, text):
        return self.base.encode(text, disallowed_special=())

    def decode(self, ids):
        return self.base.decode(ids)


class TextDataset(Dataset):
    def __init__(self, token_ids, seq_len):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.data) - self.seq_len - 1)

    def __getitem__(self, idx):
        return self.data[idx:idx + self.seq_len + 1]


# --- Training ---

def train_epoch(model, loader, optimizer, cfg, epoch, max_batches=None,
                checkpoint_fn=None):
    model.train()
    totals = {'loss': 0, 'ce_loss': 0, 'eikonal': 0, 'cocycle': 0, 'perplexity': 0}
    n = 0
    global_step = getattr(train_epoch, '_global_step', 0)

    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=False)
    for i, batch in enumerate(pbar):
        if max_batches and i >= max_batches:
            break

        batch = batch.to(cfg.device)
        optimizer.zero_grad()

        total_loss, metrics = model.loss(batch)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        for k in totals:
            totals[k] += metrics.get(k, 0)
        n += 1
        global_step += 1

        if i % 20 == 0:
            pbar.set_postfix(loss=f"{metrics['loss']:.3f}",
                             ppl=f"{metrics['perplexity']:.1f}")

        # Checkpoint every 10 batches
        if global_step % 10 == 0 and checkpoint_fn:
            avg = {k: v / n for k, v in totals.items()}
            checkpoint_fn(epoch, global_step, avg)

    train_epoch._global_step = global_step
    return {k: v / max(n, 1) for k, v in totals.items()}


@torch.no_grad()
def generate(model, tokenizer, prompt, device, max_tokens=60, temperature=0.8):
    model.eval()
    ids = tokenizer.encode(prompt)
    ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    for _ in range(max_tokens):
        # Only use last seq_len tokens to avoid OOM
        inp = ids[:, -model.cfg.seq_len:]
        logits, _ = model(inp)
        next_logits = logits[0, -1, :] / temperature
        probs = torch.softmax(next_logits, dim=0)
        next_id = torch.multinomial(probs, 1)
        ids = torch.cat([ids, next_id.unsqueeze(0)], dim=1)

        decoded = tokenizer.decode([next_id.item()])
        if '.' in decoded:
            break

    return tokenizer.decode(ids[0].tolist())


def save_checkpoint(model, optimizer, epoch, metrics, tokenizer, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'vocab_size': tokenizer.vocab_size,
        'config': {
            'n_ambient': model.cfg.n_ambient,
            'd_latent': model.cfg.d_latent,
            'd_model': model.cfg.d_model,
            'n_interaction_blocks': model.cfg.n_interaction_blocks,
            'n_transcendence_cycles': model.cfg.n_transcendence_cycles,
        },
    }, path)


def main():
    cfg = VolumeNetConfig()
    start_time = time.time()
    max_hours = 3.5  # leave 30 min buffer from 4 hours

    print("=" * 60)
    print("VolumeNet Full — Complete Architecture Training")
    print("=" * 60)

    # Data
    print("\nLoading data...")
    data_path = 'data/tinystories.txt' if os.path.exists('data/tinystories.txt') else None
    if data_path:
        text = open(data_path, 'r').read()
        print(f"Loaded TinyStories: {len(text)/1e6:.0f}MB")
    else:
        text = download_wikitext2()
    tokenizer = Tokenizer()  # full vocab, no text needed
    print(f"Encoding corpus (this may take a moment)...")
    token_ids = tokenizer.encode(text)
    print(f"Vocab: {tokenizer.vocab_size} subword tokens")
    print(f"Corpus: {len(token_ids)} tokens")

    dataset = TextDataset(token_ids, cfg.seq_len)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    print(f"Dataset: {len(dataset)} sequences of length {cfg.seq_len}")
    print(f"Batches per epoch: {len(loader)}")

    # Model
    print(f"\nBuilding VolumeNet Full...")
    print(f"  Ambient dim: {cfg.n_ambient}")
    print(f"  Latent dim: {cfg.d_latent}")
    print(f"  Interaction blocks: {cfg.n_interaction_blocks}")
    print(f"  Transcendence cycles: {cfg.n_transcendence_cycles}")
    print(f"  Device: {cfg.device}")

    model = VolumeNetFull(tokenizer.vocab_size, cfg).to(cfg.device)

    # Load transfer checkpoint if available (brain from previous training)
    transfer_path = 'checkpoint_transfer.pt'
    if os.path.exists(transfer_path):
        transfer = torch.load(transfer_path, map_location=cfg.device, weights_only=False)
        if transfer['vocab_size'] == tokenizer.vocab_size:
            model.load_state_dict(transfer['model_state_dict'])
            print(f"  Loaded brain transfer from {transfer_path}")
        else:
            print(f"  Transfer vocab mismatch ({transfer['vocab_size']} vs {tokenizer.vocab_size}), starting fresh")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.n_epochs)

    # Quick sanity check
    print("\nSanity check (1 batch)...")
    test_batch = next(iter(loader)).to(cfg.device)
    loss, metrics = model.loss(test_batch)
    loss.backward()
    print(f"  Forward+backward OK: loss={metrics['loss']:.3f}, ppl={metrics['perplexity']:.1f}")
    optimizer.zero_grad()

    # Rolling checkpoint: save every 10 batches, delete previous
    ckpt_path = 'checkpoint_rolling.pt'

    def rolling_checkpoint(epoch, step, metrics):
        save_checkpoint(model, optimizer, epoch, metrics, tokenizer, ckpt_path)

    # Training loop
    print("\n" + "=" * 60)
    print("Starting training...")
    print(f"Checkpoint saved every 10 batches to {ckpt_path}")
    print("=" * 60)

    best_loss = float('inf')
    epoch = 0
    train_epoch._global_step = 0

    while True:
        epoch += 1
        elapsed_hours = (time.time() - start_time) / 3600

        if elapsed_hours >= max_hours:
            print(f"\nTime limit reached ({elapsed_hours:.1f}h). Stopping.")
            break

        if epoch > 1:
            time_per_epoch = elapsed_hours / (epoch - 1)
            if elapsed_hours + time_per_epoch > max_hours:
                print(f"\nNot enough time for another epoch. Stopping at epoch {epoch-1}.")
                break

        train_metrics = train_epoch(model, loader, optimizer, cfg, epoch,
                                     checkpoint_fn=rolling_checkpoint)
        scheduler.step()

        elapsed = (time.time() - start_time) / 3600
        step = train_epoch._global_step
        print(f"Epoch {epoch:3d} [{elapsed:.1f}h] [step {step}] | "
              f"loss={train_metrics['loss']:.4f} "
              f"ce={train_metrics['ce_loss']:.4f} "
              f"eik={train_metrics['eikonal']:.4f} "
              f"cocycle={train_metrics['cocycle']:.4f} "
              f"ppl={train_metrics['perplexity']:.1f}")

        # Generate sample
        try:
            sample = generate(model, tokenizer, "The ", cfg.device)
            print(f"  > {sample}")
        except Exception as e:
            print(f"  > Generation failed: {e}")

        # Save best
        if train_metrics['loss'] < best_loss:
            best_loss = train_metrics['loss']
            save_checkpoint(model, optimizer, epoch, train_metrics, tokenizer,
                           'checkpoint_best.pt')

    # Final save
    print(f"\nTraining complete. {epoch-1} epochs in {(time.time()-start_time)/3600:.1f}h")
    print(f"Best loss: {best_loss:.4f}")
    save_checkpoint(model, optimizer, epoch - 1, train_metrics, tokenizer,
                   'checkpoint_final.pt')

    # Final generation samples
    print("\n--- Final Samples ---")
    for prompt in ["The ", "Every animal ", "Knowledge ", "Time ", "A sentence "]:
        try:
            sample = generate(model, tokenizer, prompt, cfg.device)
            print(f"  [{prompt}] -> {sample}")
        except Exception as e:
            print(f"  [{prompt}] -> Error: {e}")

    print("\nDone.")


if __name__ == '__main__':
    main()
