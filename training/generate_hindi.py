"""
Generate Hindi text using trained model.
"""

import os
import json
import torch
from tokenizers import Tokenizer

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "hindi_tts_small")
TOKENIZER_PATH = os.path.join(CACHE_DIR, "tokenizer", "hindi_bpe.json")
MODEL_PATH = os.path.join(CACHE_DIR, "best_model", "model.pt")

# Model params (must match training)
VOCAB_SIZE = 4096
MAX_SEQ_LEN = 512
DEPTH = 6
HEADS = 8
DIM = 512
FF_DIM = 2048

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Import model from train_hindi
from train_hindi import GPT

def generate(prompt, max_new_tokens=50, temperature=0.8, top_k=40):
    """Generate text given a prompt."""
    print(f"\nGenerating text...")
    print(f"Prompt: {prompt}")
    
    # Load tokenizer
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    
    # Load model
    model = GPT(VOCAB_SIZE, MAX_SEQ_LEN, DIM, DEPTH, HEADS, FF_DIM)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    
    # Encode prompt
    tokens = tokenizer.encode(prompt).ids
    x = torch.tensor([tokens], dtype=torch.long, device=DEVICE)
    
    print(f"\nGenerated ({max_new_tokens} tokens):")
    print("-" * 80)
    print(prompt, end="")
    
    # Generate
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Get last MAX_SEQ_LEN tokens if needed
            x_cond = x if x.size(1) <= MAX_SEQ_LEN else x[:, -MAX_SEQ_LEN:]
            
            logits = model(x_cond)
            logits = logits[:, -1, :] / temperature
            
            # Top-k sampling
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            x = torch.cat([x, next_token], dim=1)
            
            # Decode and print token
            token_text = tokenizer.decode([next_token.item()])
            print(token_text, end="", flush=True)
    
    print()
    print("-" * 80)
    
    # Decode full sequence
    full_text = tokenizer.decode(x[0].tolist())
    return full_text


if __name__ == "__main__":
    # Test with various prompts
    prompts = [
        "भारत देश",
        "आज का दिन",
        "विज्ञान और",
        "शिक्षा का",
    ]
    
    for prompt in prompts:
        generate(prompt, max_new_tokens=30, temperature=0.8, top_k=40)
        print("\n")
