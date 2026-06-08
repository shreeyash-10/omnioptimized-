#!/usr/bin/env python3
"""
TensorRT vocoder optimization for OmniVoice.

The vocoder (HiggsAudio V2) accounts for 10-20% of inference time.
Converting to TensorRT can provide 1.5-2x speedup.

Strategy:
1. Export vocoder decoder to ONNX
2. Convert ONNX to TensorRT
3. Benchmark against PyTorch
"""

import argparse
import logging
import os
import tempfile
import time

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def benchmark_vocoder_baseline(model, token_lengths: list = [100, 200, 400], num_runs: int = 10) -> dict:
    """Benchmark PyTorch vocoder."""
    logger.info("Benchmarking PyTorch vocoder...")
    
    C = model.config.num_audio_codebook
    results = {}
    
    for T in token_lengths:
        tokens = torch.zeros((C, T), dtype=torch.long, device=model.device)
        times = []
        
        for _ in range(num_runs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            audio = model.audio_tokenizer.decode(tokens.unsqueeze(0))
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        
        results[T] = {
            'pytorch_ms': np.mean(times),
            'pytorch_std': np.std(times),
        }
        
        logger.info(f"  T={T}: {np.mean(times):.1f}ms")
    
    return results


def optimize_with_torch_compile(model, num_runs: int = 10) -> dict:
    """Use torch.compile to optimize vocoder."""
    logger.info("Optimizing vocoder with torch.compile...")
    
    try:
        # Compile the audio tokenizer's decode method
        model.audio_tokenizer.decoder = torch.compile(
            model.audio_tokenizer.decoder,
            mode="reduce-overhead"
        )
        
        C = model.config.num_audio_codebook
        T = 200
        tokens = torch.zeros((C, T), dtype=torch.long, device=model.device)
        
        # Warmup
        for _ in range(3):
            _ = model.audio_tokenizer.decode(tokens.unsqueeze(0))
        
        times = []
        for _ in range(num_runs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            audio = model.audio_tokenizer.decode(tokens.unsqueeze(0))
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        
        logger.info(f"  torch.compile: {np.mean(times):.1f}ms")
        
        return {
            'compiled_ms': np.mean(times),
            'speedup': benchmark_vocoder_baseline(model, [200], 5)[200]['pytorch_ms'] / np.mean(times)
        }
        
    except Exception as e:
        logger.error(f"torch.compile failed: {e}")
        return {'error': str(e)}


def try_onnx_export(model) -> dict:
    """Attempt ONNX export of vocoder."""
    logger.info("Attempting ONNX export of vocoder...")
    
    try:
        C = model.config.num_audio_codebook
        T = 200
        dummy_tokens = torch.zeros((1, C, T), dtype=torch.long, device=model.device)
        
        onnx_path = "/tmp/vocoder_decoder.onnx"
        
        torch.onnx.export(
            model.audio_tokenizer.decoder,
            dummy_tokens,
            onnx_path,
            input_names=['audio_codes'],
            output_names=['audio_values'],
            dynamic_axes={
                'audio_codes': {2: 'sequence_length'},
                'audio_values': {2: 'audio_samples'}
            },
            opset_version=17
        )
        
        logger.info(f"ONNX export successful: {onnx_path}")
        
        onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
        logger.info(f"ONNX model size: {onnx_size_mb:.2f} MB")
        
        return {
            'export_success': True,
            'onnx_path': onnx_path,
            'size_mb': onnx_size_mb
        }
        
    except Exception as e:
        logger.error(f"ONNX export failed: {e}")
        return {
            'export_success': False,
            'error': str(e)
        }


def implement_batched_vocoder_decode(model, batch_sizes: list = [1, 2, 4], num_runs: int = 10) -> dict:
    """Test batched vocoder decoding."""
    logger.info("Benchmarking batched vocoder decode...")
    
    C = model.config.num_audio_codebook
    T = 200
    results = {}
    
    for batch_size in batch_sizes:
        tokens = torch.zeros((batch_size, C, T), dtype=torch.long, device=model.device)
        times = []
        
        for _ in range(num_runs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            
            # Decode each item (vocoder doesn't support batch natively)
            for i in range(batch_size):
                _ = model.audio_tokenizer.decode(tokens[i:i+1])
            
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        
        per_item_ms = np.mean(times) / batch_size
        results[batch_size] = {
            'total_ms': np.mean(times),
            'per_item_ms': per_item_ms,
        }
        
        logger.info(f"  batch={batch_size}: total={np.mean(times):.1f}ms, per_item={per_item_ms:.1f}ms")
    
    return results


def profile_vocoder_components(model):
    """Profile which parts of vocoder take most time."""
    logger.info("Profiling vocoder components...")
    
    import torch.profiler as profiler
    
    C = model.config.num_audio_codebook
    T = 400
    tokens = torch.zeros((C, T), dtype=torch.long, device=model.device)
    
    with profiler.profile(
        activities=[
            profiler.ProfilerActivity.CPU,
            profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        with_flops=True,
    ) as prof:
        for _ in range(3):
            audio = model.audio_tokenizer.decode(tokens.unsqueeze(0))
    
    logger.info("\n" + prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
    
    return prof


def main():
    parser = argparse.ArgumentParser(description="TensorRT Vocoder Optimization")
    parser.add_argument("--model", default="k2-fsa/OmniVoice", help="Model path")
    parser.add_argument("--profile", action="store_true", help="Run profiler")
    args = parser.parse_args()
    
    from omnivoice.models.omnivoice import OmniVoice
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading model on {device}...")
    
    model = OmniVoice.from_pretrained(args.model, device_map=device, dtype=torch.float16)
    
    baseline_results = benchmark_vocoder_baseline(model)
    
    compile_results = optimize_with_torch_compile(model)
    
    onnx_results = try_onnx_export(model)
    
    batch_results = implement_batched_vocoder_decode(model)
    
    if args.profile:
        profile_vocoder_components(model)
    
    print("\n" + "=" * 70)
    print("VOCODER OPTIMIZATION RESULTS")
    print("=" * 70)
    print("\nBaseline (PyTorch):")
    for T, data in baseline_results.items():
        print(f"  T={T}: {data['pytorch_ms']:.1f}ms")
    
    if 'error' not in compile_results:
        print(f"\ntorch.compile:")
        print(f"  {compile_results['compiled_ms']:.1f}ms ({compile_results['speedup']:.2f}x speedup)")
    
    print(f"\nONNX: {'Success' if onnx_results.get('export_success') else 'Failed'}")
    print(f"\nBatched decoding:")
    for batch, data in batch_results.items():
        print(f"  batch={batch}: {data['per_item_ms']:.1f}ms/item")
    print("=" * 70)
    
    import json
    all_results = {
        'baseline': {str(k): v for k, v in baseline_results.items()},
        'torch_compile': compile_results,
        'onnx': onnx_results,
        'batched': {str(k): v for k, v in batch_results.items()},
    }
    print("\nJSON OUTPUT:")
    print(json.dumps(all_results, indent=2, default=str))


if __name__ == "__main__":
    main()
