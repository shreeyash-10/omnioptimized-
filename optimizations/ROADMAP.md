# Inference Optimization Roadmap

## Current Baseline (L4 GPU)

| Metric | Value |
|--------|-------|
| TTFT | 570ms |
| RTF | 0.68 |
| Throughput | 1x single, 7x batched |
| GPU Util | 82% |
| Cost | ~$0.50/hr |

## Optimization Pipeline

### Phase 1: Quick Wins (This Week)

#### 1.1 TensorRT Vocoder
- **Status**: In progress
- **Target**: <10ms vocoder decode (from 21ms)
- **Impact**: ~10ms saved per request
- **Effort**: Low
- **File**: `tensorrt_vocoder/optimize_vocoder_trt.py`

#### 1.2 Continuous Batching
- **Status**: Ready
- **Target**: 2-3x throughput
- **Impact**: Handle bursty traffic efficiently
- **Effort**: Medium
- **File**: `continuous_batching/logic.py`

**Estimated Phase 1 Result:**
- TTFT: 560ms (-10ms vocoder)
- Throughput: 15x (2x continuous batching on top of 7x base)
- Cost per minute: 50% reduction

---

### Phase 2: Model Optimization (Next Week)

#### 2.1 INT8 Quantization
- **Target**: 2x speedup, 50% memory reduction
- **Impact**: Faster inference, more batching
- **Effort**: Medium
- **File**: `quantization/quantize_model.py`

#### 2.2 Semantic Caching
- **Target**: 10-100x for cache hits
- **Impact**: Popular phrases instant
- **Effort**: Low
- **File**: `caching/semantic_cache.py`

**Estimated Phase 2 Result:**
- TTFT (cold): 280ms (INT8)
- TTFT (cached): <5ms
- Memory: 50% reduction (more batch size)

---

### Phase 3: Advanced Optimization (Week 3-4)

#### 3.1 Custom CUDA Kernels
- Profile bottlenecks with Nsight
- Fuse diffusion loop operations
- Target: 20-30% speedup

#### 3.2 Multi-Instance Setup
- Load balancer (nginx/HAProxy)
- Health checks
- Horizontal scaling

#### 3.3 speculative Decoding
- Draft num_steps=2, verify with num_steps=8
- Requires model surgery
- Target: 1.5x speedup for short texts

---

## Expected Results

### By End of Week 1

| Metric | Current | Target | Improvement |
|--------|---------|--------|-------------|
| TTFT | 570ms | 400ms | 30% faster |
| Throughput | 7x | 15x | 2x |
| GPU Util | 82% | 90% | +8% |

### By End of Week 2

| Metric | Current | Target | Improvement |
|--------|---------|--------|-------------|
| TTFT (cold) | 570ms | 280ms | 50% faster |
| TTFT (cached) | 570ms | <5ms | 100x+ |
| Memory | 100% | 50% | 2x reduction |

### By End of Month

| Metric | Current | Target | Improvement |
|--------|---------|--------|-------------|
| TTFT | 570ms | 200ms | 65% faster |
| Throughput | 1x | 30x | 30x |
| Cost/req | $X | $X/3 | 3x cheaper |

---

## File Structure

```
optimizations/
├── tensorrt_vocoder/
│   ├── optimize_vocoder_trt.py   # TensorRT export & benchmark
│   └── README.md                  # Vocoder optimization notes
│
├── continuous_batching/
│   ├── logic.py                   # Batching implementation
│   └── README.md                  # Batching architecture
│
├── quantization/
│   ├── quantize_model.py          # INT8/FP8 quantization
│   └── README.md                  # Quantization guide
│
├── caching/
│   ├── semantic_cache.py          # Semantic cache implementation
│   └── README.md                  # Cache strategy
│
└── profiling/
    ├── profile_pipeline.py        # End-to-end profiling
    └── ncu_analysis.md            # Nsight Compute analysis

```

---

## Running the Optimizations

### 1. Profile current vocoder
```bash
cd ~/autoresearch-inference/optimizations/tensorrt_vocoder
python optimize_vocoder_trt.py --profile
```

### 2. Export to ONNX/TensorRT
```bash
python optimize_vocoder_trt.py --export
```

### 3. Benchmark continuous batching
```bash
cd ~/autoresearch-inference/optimizations/continuous_batching
python logic.py
```

### 4. Test semantic caching
```bash
cd ~/autoresearch-inference/optimizations/caching
python semantic_cache.py
```

### 5. Try model quantization
```bash
cd ~/autoresearch-inference/optimizations/quantization
python quantize_model.py --profile
```

---

## Profiling Tools

### PyTorch Profiler
```python
with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ],
    record_shapes=True,
) as prof:
    model.generate(text="test")

prof.export_chrome_trace("trace.json")
# Open in chrome://tracing
```

### Nsight Systems
```bash
nsys profile -o profile python script.py
nsight-sys profile.nsys-rep
```

### Nsight Compute
```bash
ncu --set full -o profile python script.py
nsight-ncu profile.ncu-rep
```

---

## Notes

### L4 Specific Optimizations
- FP16 native support (already using)
- Tensor Core utilization
- FP8 experimental (Ada architecture)
- 24GB VRAM = batch_size 8-12 for INT8

### Bottleneck Analysis
```
| Component      | Time (ms) | %    |
|----------------|-----------|------|
| Text encode    | ~50       | 10%  |
| Diffusion loop | ~400      | 70%  |
| Vocoder decode | ~21       | 4%   |
| CPU overhead   | ~100      | 16%  |
```

Primary target: Diffusion loop (70% of time)
- Reduce num_steps (done)
- Quantize (pending)
- CUDA fusion (pending)

---

## Success Metrics

Track these weekly:
- [ ] TTFT reduction (target: 50% by week 2)
- [ ] Throughput increase (target: 10x by week 2)
- [ ] Memory reduction (target: 50% by week 2)
- [ ] Cost per request (target: 3x cheaper by month end)
- [ ] Cache hit rate (target: 30%+ in production)
