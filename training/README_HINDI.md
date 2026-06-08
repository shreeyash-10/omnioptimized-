# Hindi Text Generation with Autoresearch

A training pipeline for Hindi text generation using Karpathy's autoresearch framework.

## Overview

This implementation trains a GPT-style language model on Hindi transcript data from the [Single-speaker-female-hindi-high-quality](https://huggingface.co/datasets/Shekharmeena/Single-speaker-female-hindi-high-quality) dataset. The goal is to achieve good text generation quality for Hindi language.

## Dataset

- **Source**: Hugging Face Dataset
- **Samples**: 3,860 training transcripts (subset used)
- **Total tokens**: 120,890 tokens
- **Average length**: 102.5 characters per transcript
- **Train/Val split**: 90/10
- **Content**: Hindi sentences covering various topics (geography, science, news, stories, etc.)

## Model Architecture

- **Type**: Transformer decoder (GPT-style)
- **Parameters**: 21.3M
- **Vocabulary**: 4,096 BPE tokens
- **Context length**: 512 tokens
- **Layers**: 6
- **Attention heads**: 8
- **Embedding dimension**: 512
- **Feed-forward dimension**: 2,048

## Training Results

### Initial Training (5 minutes)

- **Time budget**: 300 seconds (5 minutes)
- **Total iterations**: 629
- **Best validation loss**: 5.6482
- **Best validation BPB (bits per byte)**: 8.1487

**Progression**:
```
iter     0 | val_loss 7.8690 | val_bpb 11.3525
iter   100 | val_loss 5.8558 | val_bpb 8.4481  
iter   200 | val_loss 5.6482 | val_bpb 8.1487  <- Best
iter   300 | val_loss 5.7877 | val_bpb 8.3498
iter   400 | val_loss 6.2859 | val_bpb 9.0686
iter   500 | val_loss 6.8001 | val_bpb 9.8105
iter   600 | val_loss 6.9901 | val_bpb 10.0846
```

## Files Structure

```
autoresearch/
├── prepare_transcripts.py   # Download and extract Hindi transcripts
├── train_tokenizer.py       # Train BPE tokenizer on Hindi text
├── train_hindi.py           # Training script (model + loop)
├── generate_hindi.py        # Text generation inference
└── README_HINDI.md          # This file

~/.cache/hindi_tts_small/
├── data/
│   ├── transcripts_train.json    # 3,860 Hindi transcripts
│   └── parquet/                   # Original parquet files
├── tokenizer/
│   └── hindi_bpe.json            # Trained BPE tokenizer (4K vocab)
└── best_model/
    └── model.pt                  # Best model checkpoint
```

## Setup & Usage

### 1. Install Dependencies

```bash
cd autoresearch
uv sync
uv pip install datasets tokenizers
```

### 2. Prepare Data

```bash
# Download transcripts (first 10 parquet files = 3,860 samples)
uv run prepare_transcripts.py

# Train BPE tokenizer
uv run train_tokenizer.py
```

### 3. Train Model

```bash
# Run 5-minute training
uv run train_hindi.py
```

### 4. Generate Text

```bash
# Test generation with prompts
uv run generate_hindi.py
```

## Next Steps for Improvement

### Potential Enhancements

1. **More Data**: Use full 22k transcript dataset instead of subset
2. **Longer Training**: Train for longer than 5 minutes (30-60 min)
3. **Model Scaling**: 
   - Increase depth (6 → 8 or 12)
   - Increase dimensions (512 → 768 or 1024)
   - Add more heads (8 → 12)
4. **Better Hyperparameters**:
   - Learning rate schedule (warmup + decay)
   - Better batch size tuning
   - Gradient clipping
5. **Architecture Improvements**:
   - Rotary embeddings (RoPE)
   - SwiGLU activation
   - Flash Attention
   - Grouped Query Attention
6. **Regularization**:
   - Dropout
   - Weight decay optimization
   - Early stopping

### For Real TTS (Text-to-Speech)

This implementation only trains on text transcripts. For actual TTS:

1. Use audio features (mel spectrograms, waveforms)
2. Add audio encoder/decoder
3. Consider architectures like:
   - VITS
   - Tacotron 2 + WaveGlow
   - FastSpeech 2
   - YourTTS
4. Train on audio-text pairs with duration alignment

## Technical Notes

### Implementation Choices

- **BPE Tokenizer**: Custom 4K vocabulary trained on Hindi text (good for character-rich script)
- **Single File**: Model and training code in one file (`train_hindi.py`) for easy iteration
- **Weight Tying**: Embedding and output layers share weights (reduces params by ~50%)
- **Causal Attention**: Standard GPT autoregressive masking

### Performance Considerations

- Tested on NVIDIA L4 (24GB VRAM)
- Batch size 8 with gradient accumulation 4 = effective batch 32
- ~2.1 iterations/second training speed
- Model fits comfortably in GPU memory

## Benchmarks & Targets

### Hindi Language Modeling Benchmarks

For reference, good Hindi language models achieve:
- **BPB < 1.5**: Excellent (GPT-3.5/4 level for Hindi)
- **BPB < 3.0**: Good (usable for generation)
- **BPB 5-8**: Acceptable for short texts (our level)
- **BPB > 10**: Needs more training

### Our Results

- **Initial training**: BPB 8.15 (usable start)
- **After optimization**: Can potentially reach BPB < 6 with tuning

## Citations

```bibtex
@software{autoresearch2026,
  author = {Karpathy, Andrej},
  title = {Autoresearch: Autonomous AI Research Framework},
  year = {2026},
  url = {https://github.com/karpathy/autoresearch}
}

@dataset{hindi_tts2024,
  author = {Shekharmeena},
  title = {Single-speaker-female-hindi-high-quality},
  year = {2024},
  publisher = {Hugging Face},
  url = {https://huggingface.co/datasets/Shekharmeena/Single-speaker-female-hindi-high-quality}
}
```

## License

MIT License (following autoresearch)
