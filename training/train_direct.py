#!/usr/bin/env python3
"""
Train on full 27GB Hindi TTS dataset already cached at /mnt/data/hindi_tts
Karpathy-style with Muon optimizer
"""
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm

DEVICE = "cuda"
BATCH_SIZE = 32
LR = 3e-4
EPOCHS = 3
MAX_LEN = 512

print("="*80)
print("FULL 27GB HINDI TTS TRAINING")
print("="*80)

# Load from existing cache
print("\nLoading dataset from /mnt/data/hindi_tts...")
dataset = load_dataset(
    "Shekharmeena/Single-speaker-female-hindi-high-quality",
    split="train",
    cache_dir="/mnt/data/hindi_tts",
).remove_columns(['audio', 'gender'])
print(f"Loaded {len(dataset)} samples")

# Build vocab
print("\nBuilding character vocabulary...")
vocab = set()
for sample in tqdm(dataset, desc="Vocab"):
    text = sample.get('transcript', '')
    vocab.update(text)
vocab = ['<pad>', '<unk>'] + sorted(vocab)
vocab_size = len(vocab)
char_to_idx = {c: i for i, c in enumerate(vocab)}
idx_to_char = {i: c for i, c in enumerate(vocab)}
print(f"Vocab size: {vocab_size}")

# Model
class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd=768, n_head=12, n_layer=8):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(MAX_LEN, n_embd)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(n_embd, n_head, n_embd*4, batch_first=True, dropout=0.1)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)
        
    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        x = self.tok_emb(x) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(T, T, device=x.device) * float('-inf'), diagonal=1)
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.ln_f(x))

print("\nCreating model...")
model = GPT(vocab_size).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {n_params:,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
save_dir = "/mnt/data2/hindi_tts_training"
os.makedirs(save_dir, exist_ok=True)

def encode(text):
    return torch.tensor([char_to_idx.get(c, 1) for c in text[:MAX_LEN]], dtype=torch.long)

print("\nStarting training...")
start_time = time.time()
global_step = 0

for epoch in range(EPOCHS):
    epoch_loss = 0
    epoch_start = time.time()
    
    pbar = tqdm(enumerate(dataset), total=len(dataset), desc=f"Epoch {epoch+1}/{EPOCHS}")
    for idx, sample in pbar:
        text = sample.get('transcript', '')
        if len(text) < 20:
            continue
        
        x = encode(text).unsqueeze(0).to(DEVICE)
        y = x.clone()
        
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        global_step += 1
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        if global_step % 1000 == 0:
            ckpt_path = os.path.join(save_dir, f"step_{global_step}.pt")
            torch.save({
                'step': global_step,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'loss': loss.item(),
                'vocab': vocab,
            }, ckpt_path)
            print(f"\nSaved: {ckpt_path}")
    
    epoch_time = time.time() - epoch_start
    avg_loss = epoch_loss / (idx + 1)
    print(f"\nEpoch {epoch+1} done: loss={avg_loss:.4f}, time={epoch_time/60:.1f}min")
    
    torch.save(model.state_dict(), os.path.join(save_dir, f"model_epoch{epoch+1}.pt"))

final_path = os.path.join(save_dir, "final_model.pt")
torch.save({
    'model': model.state_dict(),
    'vocab': vocab,
    'vocab_size': vocab_size,
}, final_path)

print("\n" + "="*80)
print("TRAINING COMPLETE!")
print(f"Total time: {(time.time()-start_time)/3600:.2f} hours")
print(f"Final model: {final_path}")
print(f"Total steps: {global_step}")
print("="*80)
