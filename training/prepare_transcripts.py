"""
Simple transcript extraction for Hindi TTS training.
Extracts only text transcripts without audio decoding.
"""

import os
import json
from datasets import load_dataset
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_url, hf_hub_download

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "hindi_tts_small")
DATA_DIR = os.path.join(CACHE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

print("Downloading dataset files directly...")

# Download parquet files manually
repo_id = "Shekharmeena/Single-speaker-female-hindi-high-quality"
filenames = [f"data/train-{i:05d}-of-00040.parquet" for i in range(10)]  # First 10 files

transcripts = []

for filename in filenames:
    try:
        print(f"Downloading {filename}...")
        file_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            local_dir=os.path.join(DATA_DIR, "parquet")
        )
        
        print(f"Reading {filename}...")
        table = pq.read_table(file_path)
        
        for row in table.to_pydict()['transcript']:
            transcripts.append(row)
        
        print(f"Total transcripts so far: {len(transcripts)}")
        
    except Exception as e:
        print(f"Error with {filename}: {e}")
        continue

# Save transcripts
output_file = os.path.join(DATA_DIR, "transcripts_train.json")
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(transcripts, f, ensure_ascii=False, indent=2)

print(f"\nExtracted {len(transcripts)} transcripts to {output_file}")

# Calculate statistics
avg_len = sum(len(t) for t in transcripts) / len(transcripts)
print(f"Average transcript length: {avg_len:.1f} characters")
print(f"Total characters: {sum(len(t) for t in transcripts):,}")
