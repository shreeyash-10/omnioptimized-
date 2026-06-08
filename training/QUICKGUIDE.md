# Quick Start Guide - Hindi Text Generation

## Prerequisites Done ✅
- Dependencies installed
- Dataset extracted (3,860 transcripts)
- Tokenizer trained (4K vocab)
- Model trained (5 min, best val_loss: 5.65)

## Quick Commands

### Generate Hindi Text
```bash
cd /home/ubuntu/autoresearch
uv run generate_hindi.py
```

### Retrain with Different Parameters
Edit `train_hindi.py` and modify:
- `DEPTH = 6` (try 8 or 12)
- `DIM = 512` (try 768)  
- `LEARNING_RATE = 3e-4` (try 1e-4)
- `TIME_BUDGET = 300` (increase to 1800 for 30min)

Then run:
```bash
uv run train_hindi.py
```

### Use More Data
Edit `prepare_transcripts.py`:
- Change `range(10)` to `range(40)` for all training files
- Re-run: `uv run prepare_transcripts.py && uv run train_tokenizer.py`

### Test Different Prompts
Add to `generate_hindi.py` prompts list:
```python
prompts = [
    "आपका स्वागत है",
    "भारत की राजधानी",
    "प्रौद्योगिकी के क्षेत्र में",
]
```

## Key Results
- **Best loss**: 5.6482 (after ~200 iterations)
- **Model size**: 21.3M parameters
- **Training tokens**: 108,801
- **Generation**: Can produce Hindi character sequences

## To Improve
1. Use full dataset (22k samples)
2. Train longer (30-60 min)
3. Larger model (8-12 layers, 768-1024 dim)
4. Better hyperparameters
5. Add validation early stopping

## Files Location
- **Data**: `~/.cache/hindi_tts_small/data/`
- **Tokenizer**: `~/.cache/hindi_tts_small/tokenizer/`
- **Model**: `~/.cache/hindi_tts_small/best_model/`

---
All setup complete! Model ready for experimentation.
