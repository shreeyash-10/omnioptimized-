# autoresearch-inference

This is an autonomous inference optimization experiment for OmniVoice, following Karpathy's autoresearch methodology but targeting production inference efficiency instead of validation loss.

## Setup

To set up a new experiment:

1. **Create the experiment directory**: Already done at `~/autoresearch-inference`
2. **Read the in-scope files**: 
   - `/home/ubuntu/OmniVoice/omnivoice/models/omnivoice.py` — Core model architecture
   - `/home/ubuntu/OmniVoice/omnivoice/cli/infer.py` — Single-item inference CLI
   - `/home/ubuntu/OmniVoice/omnivoice/cli/infer_batch.py` — Batch inference CLI
   - `/home/ubuntu/OmniVoice/omnivoice/training/builder.py` — Model/dataloader builders
3. **Initialize results.tsv**: Create with header row
4. **Run baseline benchmark**: Establish baseline metrics

## The Metrics

Unlike training autoresearch (val_bpb), we optimize for:

| Metric | Description | Target |
|--------|-------------|--------|
| TTFT | Time to first audio chunk | <500ms |
| Throughput | Audio minutes per second | Higher is better |
| RTF | Real-time factor (gen_time/audio_dur) | <0.1 is good |
| GPU Util | GPU utilization % | >80% |
| VRAM | Peak memory usage | Lower is better |

You can also compute:
```
score = 0.35 * throughput_norm + 0.25 * gpu_util_norm - 0.20 * ttft_norm - 0.20 * latency_norm
```

## Experiments

Each experiment:
1. Modifies inference stack (NOT training code)
2. Runs benchmark
3. Compares metrics to baseline
4. Keeps or discards

**Time budget**: Each benchmark run takes ~2-5 minutes depending on samples.

## What You CAN Do

- Modify files in `autoresearch-inference/scripts/`
- Create new optimization scripts
- Patch OmniVoice inference code (create copies in scripts/)
- Modify benchmark harness
- Add new dependencies to `pyproject.toml`

## What You CANNOT Do

- Modify training code permanently (only inference matters)
- Break existing functionality
- Skip the benchmark validation

## Optimization Priority

### Tier 1 (DO FIRST - Highest ROI)

1. **Continuous Batching**
   - Current: Static batches, no dynamic scheduling
   - Target: vLLM/SGLang-style continuous batching
   - Expected: 2-5x throughput
   - Files to create: `scripts/batch.py`

2. **Streaming Generation**
   - Current: `model.generate()` returns full audio
   - Target: `model.generate_stream()` yields chunks
   - Expected: TTFT <500ms
   - Files to create: `scripts/stream.py`
   - Implementation: Modify iterative unmasking in `omnivoice.py:476-601`

3. **FlashAttention Optimization**
   - Current: Supports flex_attn, flash_attn_2, sdpa
   - Verify: Is FlashAttention actually being used?
   - Expected: 20-50% speedup if not active

### Tier 2

4. **CUDA Graphs**
   - `torch.compile(model)` + `torch.cuda.CUDAGraph()`
   - Expected: 10-30% for fixed-shape inference

5. **TensorRT Vocoder**
   - HiggsAudio V2 decoder → ONNX → TensorRT
   - Expected: 1.5-2x for decode step

6. **Quantization**
   - Try BF16 (already using), FP8, INT8
   - MUST measure audio quality (MOS impact)

### Tier 3

7. **Prefix Cache** - Cache speaker/style embeddings
8. **Paged KV Cache** - For autoregressive parts
9. **Request Scheduler** - Production serving layer

## Output Format

Benchmark outputs:
```
---
ttft_ms:          234.5
throughput:       12.3
rtf:              0.045
gpu_util:         78.5
peak_vram_mb:     12456.7
latency_ms:       1523.4
score:            0.823
---
```

## Logging Results

Log to `results/results.tsv` (tab-separated):

```
timestamp	ttft_ms	throughput	rtf	gpu_util	vram_gb	status	description
```

Example:
```
timestamp	ttft_ms	throughput	rtf	gpu_util	vram_gb	status	description
2024-06-07T00:00	1523.4	8.5	0.078	65.2	12.1	keep	baseline
2024-06-07T00:15	1245.6	11.2	0.059	72.4	12.1	keep	flash_attn enabled
2024-06-07T00:30	1102.3	14.8	0.045	78.9	12.3	keep	cuda graphs added
```

## The Experiment Loop

LOOP FOREVER:

1. Check current state: read `results/results.tsv`
2. Implement next optimization from priority list
3. Run benchmark: `python benchmarks/benchmark.py`
4. Parse results
5. Log to TSV
6. Compare to baseline:
   - Better score → keep changes
   - Worse score → discard/revert
7. Move to next optimization

**NEVER STOP**: Run autonomously until interrupted. The user may be AFK.

## Key Files to Hack

| File | Purpose |
|------|---------|
| `omnivoice.py:476-601` | `generate()` method - add streaming |
| `omnivoice.py:787-900` | `_generate_chunked()` - chunk processing |
| `omnivoice.py:710-748` | `_decode_and_post_process()` - vocoder call |
| `infer_batch.py:349-403` | `run_inference_batch()` - batch scheduling |

## Research References

- vLLM: https://github.com/vllm-project/vllm (continuous batching, paged attention)
- SGLang: https://github.com/sgl-project/sglang (structured generation, radix attention)
- TensorRT-LLM: https://github.com/NVIDIA/TensorRT-LLM (CUDA kernels, KV cache)
- Baseten: Production inference patterns

## Quality Guardrails

When trying quantization or aggressive optimizations:
1. Run quality check (MOS/WER if available, or subjective)
2. Log quality score alongside inference metrics
3. Discard if quality degradation >5%

## VRAM Constraints

G6 GPU: 24GB VRAM (typical)
- Current usage: ~12GB for model + buffers
- Allow up to 20GB for optimizations
- OOM = discard immediately
