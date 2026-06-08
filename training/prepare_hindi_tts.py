"""
One-time data preparation for Hindi TTS training.
Downloads Hindi TTS dataset and trains a BPE tokenizer on transcripts.

Usage:
    python prepare_hindi_tts.py

Data and tokenizer are stored in ~/.cache/hindi_tts/.
"""

import os
import sys
import time
import math
import argparse
import pickle
from pathlib import Path
import json

import torch
import numpy as np
from datasets import load_dataset
from tqdm import tqdm
import rustbpe
import tiktoken
import soundfile as sf

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

MAX_SEQ_LEN = 2048
TIME_BUDGET = 300
EVAL_TOKENS = 40 * 524288
SAMPLE_RATE = 22050

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CACHE_DIR = os.path.join("/mnt/data2", "hindi_tts_training")
DATA_DIR = os.path.join(CACHE_DIR, "data")
TOKENIZER_DIR = os.path.join(CACHE_DIR, "tokenizer")
VOCAB_SIZE = 4096

# BPE split pattern for Hindi text
SPLIT_PATTERN = r"""'[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|unk|>"]

# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------

def download_hindi_dataset():
    """Download the Hindi TTS dataset from Hugging Face."""
    os.makedirs(DATA_DIR, exist_ok=True)
    print("Downloading Hindi TTS dataset...")
    
    dataset = load_dataset(
        "Shekharmeena/Single-speaker-female-hindi-high-quality",
        split="train",
        trust_remote_code=True
    )
    
    # Save dataset
    dataset.save_to_disk(os.path.join(DATA_DIR, "train"))
    
    # Download test set
    test_dataset = load_dataset(
        "Shekharmeena/Single-speaker-female-hindi-high-quality",
        split="test",
        trust_remote_code=True
    )
    test_dataset.save_to_disk(os.path.join(DATA_DIR, "test"))
    
    print(f"Downloaded {len(dataset)} training samples")
    print(f"Downloaded {len(test_dataset)} test samples")
    
    return dataset, test_dataset


def prepare_audio_data(dataset, split_name="train"):
    """Process and save audio data as tensors."""
    audio_dir = os.path.join(DATA_DIR, "audio", split_name)
    os.makedirs(audio_dir, exist_ok=True)
    
    print(f"Processing {split_name} audio data...")
    
    transcripts = []
    
    for idx, item in enumerate(tqdm(dataset)):
        try:
            audio_array = item['audio']['array']
            audio_sr = item['audio']['sampling_rate']
            transcript = item['transcript']
            
            if audio_sr != SAMPLE_RATE:
                import librosa
                audio_array = librosa.resample(audio_array, orig_sr=audio_sr, target_sr=SAMPLE_RATE)
            
            audio_tensor = torch.FloatTensor(audio_array)
            save_path = os.path.join(audio_dir, f"audio_{idx:06d}.pt")
            torch.save(audio_tensor, save_path)
            
            transcripts.append({
                'idx': idx,
                'transcript': transcript,
                'duration': len(audio_array) / SAMPLE_RATE
            })
            
        except Exception as e:
            print(f"Error processing sample {idx}: {e}")
            continue
    
    with open(os.path.join(DATA_DIR, f"transcripts_{split_name}.json"), 'w', encoding='utf-8') as f:
        json.dump(transcripts, f, ensure_ascii=False, indent=2)
    
    print(f"Processed {len(transcripts)} {split_name} samples")
    return transcripts


# ---------------------------------------------------------------------------
# Tokenizer training
# ---------------------------------------------------------------------------

def train_tokenizer(dataset):
    """Train BPE tokenizer on Hindi transcripts."""
    os.makedirs(TOKENIZER_DIR, exist_ok=True)
    
    print("Training BPE tokenizer on Hindi transcripts...")
    
    # Extract all transcripts
    transcripts = []
    for item in tqdm(dataset):
        transcripts.append(item['transcript'])
    
    # Train BPE
    tokenizer_path = os.path.join(TOKENIZER_DIR, "hindi_bpe.bin")
    
    rustbpe.train_tokenizer(
        data='\n'.join(transcripts),
        save_path=tokenizer_path,
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        pattern=SPLIT_PATTERN
    )
    
    print(f"Tokenizer saved to {tokenizer_path}")
    return tokenizer_path


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def encode_text(tokenizer, text):
    """Encode text using the trained tokenizer."""
    return tokenizer.encode_ordinary(text)


def decode_tokens(tokenizer, tokens):
    """Decode tokens back to text."""
    return tokenizer.decode(tokens)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download")
    parser.add_argument("--skip-audio", action="store_true", help="Skip audio processing")
    parser.add_argument("--skip-tokenizer", action="store_true", help="Skip tokenizer training")
    args = parser.parse_args()
    
    os.makedirs(CACHE_DIR, exist_ok=True)
    
    # Download dataset
    if not args.skip_download:
        train_dataset, test_dataset = download_hindi_dataset()
    else:
        print("Skipping dataset download")
        from datasets import load_from_disk
        train_dataset = load_from_disk(os.path.join(DATA_DIR, "train"))
        test_dataset = load_from_disk(os.path.join(DATA_DIR, "test"))
    
    # Process audio
    if not args.skip_audio:
        train_transcripts = prepare_audio_data(train_dataset, "train")
        test_transcripts = prepare_audio_data(test_dataset, "test")
    else:
        print("Skipping audio processing")
    
    # Train tokenizer
    if not args.skip_tokenizer:
        tokenizer_path = train_tokenizer(train_dataset)
    else:
        print("Skipping tokenizer training")
    
    print("\nData preparation complete!")
    print(f"Data directory: {DATA_DIR}")
    print(f"Tokenizer directory: {TOKENIZER_DIR}")


if __name__ == "__main__":
    main()
