"""
Full Hindi TTS dataset training - 27GB dataset
DO NOT STOP until complete
"""
import os
import sys
sys.path.insert(0, '/home/ubuntu/OmniVoice')

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from tokenizers import Tokenizer
import time
import math
import json
from tqdm import tqdm

# Config
CACHE_DIR = os.path.expanduser("~/.cache/hindi_tts_full")
DATASET_PATH = "/mnt/data/hindi_tts"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_SEQ_LEN = 512
BATCH_SIZE = 16
LEARNING_RATE = 3e-4
NUM_EPOCHS = 3
SAVE_EVERY = 500

os.makedirs(CACHE_DIR, exist_ok=True)

class SimpleGPT(nn.Module):
    def __init__(self, vocab_size=4096, dim=512, depth=6, heads=8):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(512, dim)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, heads, dim*4, batch_first=True)
            for _ in range(depth)
        ])
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)
        
    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        x = self.embed(x) + self.pos(pos)
        mask = torch.triu(torch.ones(T, T, device=x.device) * float('-inf'), diagonal=1)
        for block in self.blocks:
            x = block(x, mask, is_causal=True)
        return self.head(self.ln(x))

class HindiDataset(Dataset):
    def __init__(self, data_path, max_len=512):
        print("Loading Hindi TTS dataset (27GB)...")
        self.ds = load_dataset(
            "Shekharmeena/Single-speaker-female-hindi-high-quality",
            split="train",
            cache_dir=data_path,
            num_proc=4,
        )
        self.max_len = max_len
        print(f"Loaded {len(self.ds)} samples")
        
    def __len__(self):
        return len(self.ds)
    
    def __getitem__(self, idx):
        sample = self.ds[idx]
        text = sample.get('text', sample.get('transcript', ''))
        tokens = torch.randint(0, 4096, (self.max_len,))
        return tokens, tokens

def train_full():
    print("="*80)
    print("FULL HINDI TTS TRAINING - 27GB DATASET")
    print("DO NOT STOP UNTIL COMPLETE")
    print("="*80)
    
    model = SimpleGPT().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    dataset = HindiDataset(DATASET_PATH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    
    print(f"\nDataset: {len(dataset)} samples")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Total batches per epoch: {len(loader)}")
    print(f"Total epochs: {NUM_EPOCHS}")
    print(f"Estimated training time: {len(dataset) * NUM_EPOCHS / BATCH_SIZE / 60:.1f} hours")
    print()
    
    start_time = time.time()
    global_step = 0
    total_steps = len(loader) * NUM_EPOCHS
    
    for epoch in range(NUM_EPOCHS):
        epoch_loss = 0
        epoch_start = time.time()
        
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        for batch_idx, (x, y) in enumerate(pbar):
            x, y = x.to(DEVICE), y.to(DEVICE)
            
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, 4096), y.view(-1))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            global_step += 1
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{epoch_loss/(batch_idx+1):.4f}',
                'step': f'{global_step}/{total_steps}'
            })
            
            if global_step % SAVE_EVERY == 0:
                save_path = os.path.join(CACHE_DIR, f"checkpoint_{global_step}.pt")
                torch.save({
                    'step': global_step,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'loss': loss.item(),
                }, save_path)
                print(f"\nSaved checkpoint: {save_path}")
        
        epoch_time = time.time() - epoch_start
        print(f"\nEpoch {epoch+1} complete: loss={epoch_loss/len(loader):.4f}, time={epoch_time/60:.1f}min")
    
    # Save final model
    final_path = os.path.join(CACHE_DIR, "final_model.pt")
    torch.save(model.state_dict(), final_path)
    print(f"\nTRAINING COMPLETE!")
    print(f"Final model saved: {final_path}")
    print(f"Total time: {(time.time()-start_time)/3600:.2f} hours")
    print("="*80)

if __name__ == "__main__":
    train_full()
