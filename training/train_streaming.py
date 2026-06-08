#!/usr/bin/env python3
"""
Stream Hindi TTS dataset and train directly.
No disk save required - use cached dataset at /mnt/data/hindi_tts
"""
import os
import sys
sys.path.insert(0, '/home/ubuntu/autoresearch')

os.environ["HF_DATASETS_CACHE"] = "/mnt/data/hindi_tts"

from datasets import load_dataset
from tokenizers import Tokenizer
import torch
import torch.nn as nn
from torch.nn import functional as F
from tqdm import tqdm
import time

# Use existing cached dataset
CACHE_DIR = "/mnt/data2/hindi_tts_training"
os.makedirs(CACHE_DIR, exist_ok=True)

# Load existing tokenizer if available
TOKENIZER_PATH = os.path.join(CACHE_DIR, "tokenizer", "hindi_bpe.json")

# Create simple tokenizer if needed
if not os.path.exists(TOKENIZER_PATH):
    print("Creating vocabulary from dataset...")
    dataset = load_dataset(
        "Shekharmeena/Single-speaker-female-hindi-high-quality",
        split="train",
        cache_dir="/mnt/data/hindi_tts",
        num_proc=4,
    )
    
    # Build vocab from transcripts
    vocab = set()
    for sample in tqdm(dataset, desc="Building vocab"):
        text = sample.get('transcript', '')
        vocab.update(text)
    
    vocab = sorted(vocab)
    vocab_size = len(vocab) + 3  # +3 for special tokens
    print(f"Vocab size: {vocab_size}")
    
    # Save vocab
    import json
    with open(os.path.join(CACHE_DIR, "vocab.json"), 'w') as f:
        json.dump({'vocab': vocab, 'size': vocab_size}, f)
else:
    vocab_size = 4096

print(f"Ready for training with vocab_size={vocab_size}")

# GPT Model
class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd=512, n_head=8, n_layer=6):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(512, n_embd)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(n_embd, n_head, n_embd*4, batch_first=True)
            for _ in range(n_layer)
        ])
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)
    
    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        x = self.tok_emb(x) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(T, T, device=x.device) * float('-inf'), diagonal=1)
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.ln(x))

# Training
device = "cuda"
model = GPT(vocab_size if vocab_size > 0 else 4096).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

print("Starting training...")
print("Loading dataset from /mnt/data/hindi_tts")

dataset = load_dataset(
    "Shekharmeena/Single-speaker-female-hindi-high-quality",
    split="train",
    cache_dir="/mnt/data/hindi_tts",
    num_proc=4,
)

print(f"Dataset: {len(dataset)} samples")

# Simple character-level encoding
def encode(text, max_len=512):
    tokens = [ord(c) % vocab_size for c in text[:max_len]]
    while len(tokens) < max_len:
        tokens.append(0)
    return torch.tensor(tokens[:max_len])

# Training loop
start = time.time()
for epoch in range(3):
    losses = []
    for idx, sample in enumerate(tqdm(dataset, desc=f"Epoch {epoch+1}")):
        text = sample.get('transcript', '')
        if len(text) < 10:
            continue
            
        x = encode(text).unsqueeze(0).to(device)
        y = x.clone()
        
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size if vocab_size > 0 else 4096), y.view(-1))
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if idx % 100 == 0 and idx > 0:
            print(f"  step {idx}: loss={sum(losses[-100:])/100:.4f}")
    
    avg_loss = sum(losses) / len(losses)
    print(f"Epoch {epoch+1} complete: avg_loss={avg_loss:.4f}")
    
    # Save checkpoint
    torch.save(model.state_dict(), os.path.join(CACHE_DIR, f"model_epoch{epoch+1}.pt"))
    print(f"Saved checkpoint: model_epoch{epoch+1}.pt")

print(f"\nTraining complete! Time: {(time.time()-start)/60:.1f} minutes")
