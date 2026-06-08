"""
Modified training script for Hindi text generation.
Based on nanochat autoresearch architecture.
"""

import os
import sys
import time
import json
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F
from tokenizers import Tokenizer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "hindi_tts_small")
TOKENIZER_PATH = os.path.join(CACHE_DIR, "tokenizer", "hindi_bpe.json")
DATA_PATH = os.path.join(CACHE_DIR, "data", "transcripts_train.json")

TIME_BUDGET = 300  # 5 minutes
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model architecture
VOCAB_SIZE = 4096
MAX_SEQ_LEN = 512  # Adjusted for shorter texts
DEPTH = 6
HEADS = 8
DIM = 512
FF_DIM = 2048

# Training parameters
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
DEVICE_BATCH_SIZE = 8
GRAD_ACCUM_STEPS = BATCH_SIZE // DEVICE_BATCH_SIZE

# ---------------------------------------------------------------------------
# Model Definition
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, dim, heads, max_seq_len):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        
        self.register_buffer('mask', torch.tril(torch.ones(max_seq_len, max_seq_len)))
    
    def forward(self, x):
        B, T, C = x.size()
        
        qkv = self.qkv(x).reshape(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.masked_fill(self.mask[:T, :T] == 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.out(out)


class MLP(nn.Module):
    def __init__(self, dim, ff_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, dim)
        self.act = nn.GELU()
    
    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, heads, ff_dim, max_seq_len):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, heads, max_seq_len)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, ff_dim)
    
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, max_seq_len, dim, depth, heads, ff_dim):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_seq_len, dim)
        self.blocks = nn.ModuleList([
            Block(dim, heads, ff_dim, max_seq_len) for _ in range(depth)
        ])
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        
        # Weight tying
        self.head.weight = self.tok_emb.weight
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        
        tok_emb = self.tok_emb(idx)
        pos_emb = self.pos_emb(pos)
        x = tok_emb + pos_emb
        
        for block in self.blocks:
            x = block(x)
        
        x = self.ln_f(x)
        logits = self.head(x)
        
        return logits
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_data():
    """Load and tokenize transcripts."""
    print("Loading tokenizer...")
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    
    print("Loading transcripts...")
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        transcripts = json.load(f)
    
    print(f"Tokenizing {len(transcripts)} transcripts...")
    all_tokens = []
    for text in transcripts:
        tokens = tokenizer.encode(text).ids
        all_tokens.extend(tokens)
    
    print(f"Total tokens: {len(all_tokens):,}")
    
    # Split into train/val (90/10)
    split_idx = int(len(all_tokens) * 0.9)
    train_tokens = all_tokens[:split_idx]
    val_tokens = all_tokens[split_idx:]
    
    print(f"Train tokens: {len(train_tokens):,}")
    print(f"Val tokens: {len(val_tokens):,}")
    
    return train_tokens, val_tokens, tokenizer


class DataLoader:
    def __init__(self, tokens, max_seq_len, batch_size):
        self.tokens = tokens
        self.max_seq_len = max_seq_len
        self.batch_size = batch_size
    
    def get_batch(self):
        """Get a random batch."""
        indices = torch.randint(len(self.tokens) - self.max_seq_len, (self.batch_size,))
        x = torch.stack([torch.tensor(self.tokens[i:i+self.max_seq_len], dtype=torch.long) for i in indices])
        y = torch.stack([torch.tensor(self.tokens[i+1:i+1+self.max_seq_len], dtype=torch.long) for i in indices])
        return x, y

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train():
    print("=" * 80)
    print("Hindi Text Generation Training")
    print("=" * 80)
    
    # Load data
    train_tokens, val_tokens, tokenizer = load_data()
    
    # Create model
    print("\nCreating model...")
    model = GPT(VOCAB_SIZE, MAX_SEQ_LEN, DIM, DEPTH, HEADS, FF_DIM)
    model = model.to(DEVICE)
    
    n_params = model.count_parameters()
    print(f"Model parameters: {n_params:,}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    # Data loaders
    train_loader = DataLoader(train_tokens, MAX_SEQ_LEN, DEVICE_BATCH_SIZE)
    val_loader = DataLoader(val_tokens, MAX_SEQ_LEN, DEVICE_BATCH_SIZE)
    
    # Training loop
    print("\nStarting training...")
    start_time = time.time()
    iter_num = 0
    best_val_loss = float('inf')
    
    while True:
        # Check time budget
        elapsed = time.time() - start_time
        if elapsed > TIME_BUDGET:
            print(f"\nTime budget exhausted ({TIME_BUDGET}s)")
            break
        
        # Train
        model.train()
        for _ in range(GRAD_ACCUM_STEPS):
            x, y = train_loader.get_batch()
            x, y = x.to(DEVICE), y.to(DEVICE)
            
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))
            loss.backward()
        
        optimizer.step()
        optimizer.zero_grad()
        
        # Validate every 100 iterations
        if iter_num % 100 == 0:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _ in range(10):
                    x, y = val_loader.get_batch()
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    logits = model(x)
                    loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))
                    val_losses.append(loss.item())
            
            val_loss = sum(val_losses) / len(val_losses)
            val_bpb = val_loss / math.log(2)  # bits per byte
            
            print(f"iter {iter_num:5d} | val_loss {val_loss:.4f} | val_bpb {val_bpb:.4f} | time {elapsed:.1f}s")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                # Save best model
                save_dir = os.path.join(CACHE_DIR, "best_model")
                os.makedirs(save_dir, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(save_dir, "model.pt"))
                print(f"  -> Saved best model (val_loss={val_loss:.4f})")
        
        iter_num += 1
    
    print("\n" + "=" * 80)
    print(f"Training complete!")
    print(f"Best val_loss: {best_val_loss:.4f}")
    print(f"Total iterations: {iter_num}")
    print(f"Total time: {time.time() - start_time:.1f}s")
    print("=" * 80)
    
    return best_val_loss


if __name__ == "__main__":
    train()
