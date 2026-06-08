"""
Train BPE tokenizer on Hindi transcripts using tokenizers library.
"""

import os
import json
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "hindi_tts_small")
DATA_DIR = os.path.join(CACHE_DIR, "data")
TOKENIZER_DIR = os.path.join(CACHE_DIR, "tokenizer")
os.makedirs(TOKENIZER_DIR, exist_ok=True)

# Load transcripts
print("Loading transcripts...")
with open(os.path.join(DATA_DIR, "transcripts_train.json"), 'r', encoding='utf-8') as f:
    transcripts = json.load(f)

print(f"Loaded {len(transcripts)} transcripts")

# Save to temp file for training
temp_file = os.path.join(DATA_DIR, "all_transcripts.txt")
with open(temp_file, 'w', encoding='utf-8') as f:
    f.write('\n'.join(transcripts))

# BPE configuration
VOCAB_SIZE = 4096
SPECIAL_TOKENS = ["<|bos|>", "<|pad|>", "<|unk|>", "<|eos|>"]

# Train BPE
print("Training BPE tokenizer...")
tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
tokenizer.pre_tokenizer = Whitespace()
tokenizer.post_processor = TemplateProcessing(
    single="<|bos|> $A <|eos|>",
    special_tokens=[
        ("<|bos|>", 0),
        ("<|eos|>", 3),
    ],
)

trainer = BpeTrainer(
    vocab_size=VOCAB_SIZE,
    special_tokens=SPECIAL_TOKENS,
    show_progress=True
)

tokenizer.train(files=[temp_file], trainer=trainer)

# Save tokenizer
tokenizer_path = os.path.join(TOKENIZER_DIR, "hindi_bpe.json")
tokenizer.save(tokenizer_path)

print(f"Tokenizer saved to {tokenizer_path}")

# Test tokenizer
print("\nTesting tokenizer...")
test_text = transcripts[0]
encoded = tokenizer.encode(test_text)
print(f"Original: {test_text}")
print(f"Encoded ({len(encoded.ids)} tokens): {encoded.ids[:20]}...")
print(f"Decoded: {tokenizer.decode(encoded.ids)}")

print(f"\nTokenizer vocabulary size: {tokenizer.get_vocab_size()}")

# Clean up
os.remove(temp_file)
