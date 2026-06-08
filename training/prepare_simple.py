"""
Simple data preparation for Hindi TTS training.
Downloads dataset using streaming to avoid disk space issues.
"""

import os
from datasets import load_dataset
from tqdm import tqdm

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "hindi_tts_small")
DATA_DIR = os.path.join(CACHE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

print("Loading Hindi TTS dataset in streaming mode...")
dataset = load_dataset(
    "Shekharmeena/Single-speaker-female-hindi-high-quality",
    split="train",
    streaming=True,
    trust_remote_code=True
)

print("Extracting transcripts...")
transcripts = []
for idx, item in enumerate(tqdm(dataset, total=15400)):
    if idx >= 5000:  # Use subset for testing
        break
    transcripts.append(item['transcript'])

# Save transcripts
import json
output_file = os.path.join(DATA_DIR, "transcripts_train.json")
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(transcripts, f, ensure_ascii=False, indent=2)

print(f"\nDownloaded {len(transcripts)} transcripts to {output_file}")
