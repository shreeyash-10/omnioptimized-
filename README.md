# autoresearch-inference

Production inference optimization for OmniVoice using Karpathy-style autonomous experimentation.

## Goal

Optimize for production inference efficiency, NOT val_loss. Target metrics:
- TTFT (Time to First Token/Chunk) 
- Throughput (audio minutes per second)
- RTF (Real-Time Factor: generation_time / audio_duration)
- GPU Utilization
- Concurrent sessions
- Cost per audio minute

## Philosophy

Training improvements might buy you 2-10% quality. Inference improvements can buy you 5-10x throughput and dramatically lower serving cost. This is exactly what vLLM, SGLang, TensorRT-LLM, and modern inference teams optimize.

## Metric

We use a weighted score:
```
score = 0.35 * throughput_norm 
      + 0.25 * gpu_util_norm 
      - 0.20 * ttft_norm 
      - 0.20 * latency_norm
```

Or simpler: **Cost per generated audio minute** - what production teams ultimately care about.

## Optimization Tiers

### Tier 1 (Huge ROI)
1. **Continuous batching** - multiple requests → single active batch (2-5x throughput)
2. **Streaming generation** - first audio <500ms (currently generates full audio then returns)
3. **FlashAttention** - 20-50% speedup (OmniVoice already supports flex_attn/flash_attn_2/sdpa)

### Tier 2
4. **CUDA Graphs** - torch.compile + CUDAGraph (10-30%)
5. **TensorRT Vocoder** - PyTorch → ONNX → TensorRT (1.5-2x for decoder)
6. **Quantization** - BF16/FP8/INT8 (measure MOS impact)

### Tier 3
7. **Prefix Cache** - cache speaker/style embeddings
8. **Paged KV Cache** - for autoregressive decoding
9. **Request Scheduler** - queue, dynamic batching, priority lanes

## Current Baseline

OmniVoice architecture:
- Diffusion LM-style TTS with LLM backbone (Qwen2.5-0.5B default)
- 8 codebook layers, iterative unmasking (32 steps default)
- Audio tokenizer: HiggsAudio V2
- Supports: flex_attention, flash_attn_2, sdpa backends
- RTF claimed: as low as 0.025 (40x faster than real-time)

Gaps:
- No continuous batching (batches are static per-request)
- No streaming output (generates full audio then returns)
- No serving infrastructure
- No request scheduler
- No prefix caching

## Directory Structure

```
autoresearch-inference/
├── README.md              # This file
├── program.md             # Agent instructions
├── benchmarks/
│   └── benchmark.py       # Benchmark harness
├── scripts/
│   ├── serve.py           # Serving infrastructure
│   ├── batch.py           # Continuous batching
│   └── stream.py          # Streaming generation
├── results/
│   └── results.tsv        # Experiment results
└── pyproject.toml         # Dependencies
```

## Running Experiments

```bash
# Run benchmark
python benchmarks/benchmark.py --model k2-fsa/OmniVoice --num_samples 100

# Results logged to results/results.tsv
```
