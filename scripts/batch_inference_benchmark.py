#!/usr/bin/env python3
"""
Batch Inference Benchmark with Chunking

Tests true parallel batch inference vs sequential processing.
Implements streaming chunk generation for low TTFT.
"""

import argparse
import json
import logging
import time
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import torch
import soundfile as sf
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    strategy: str
    total_time_ms: float
    total_audio_s: float
    throughput: float
    avg_latency_ms: float
    batch_size: int


def warmup(model, num_warmup: int = 3):
    """Warmup model for accurate benchmarking."""
    logger.info("Warming up model...")
    for _ in range(num_warmup):
        _ = model.generate(text="Warmup", num_step=8)
    logger.info("Warmup complete")


def benchmark_sequential(model, texts: List[str], num_step: int = 8) -> BenchmarkResult:
    """Process requests one at a time."""
    logger.info(f"Sequential: {len(texts)} requests")
    
    audios = []
    latencies = []
    total_start = time.perf_counter()
    
    for text in texts:
        torch.cuda.synchronize()
        start = time.perf_counter()
        audio = model.generate(text=text, num_step=num_step)[0]
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - start) * 1000)
        audios.append(audio)
    
    total_time = (time.perf_counter() - total_start) * 1000
    total_audio = sum(len(a) for a in audios) / 24000
    
    return BenchmarkResult(
        strategy="sequential",
        total_time_ms=total_time,
        total_audio_s=total_audio,
        throughput=total_audio / (total_time / 1000),
        avg_latency_ms=np.mean(latencies),
        batch_size=1
    )


def benchmark_batch(model, texts: List[str], batch_size: int, num_step: int = 8) -> BenchmarkResult:
    """True parallel batch inference."""
    logger.info(f"Batch (size={batch_size}): {len(texts)} requests")
    
    all_audios = []
    batch_times = []
    total_start = time.perf_counter()
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        
        torch.cuda.synchronize()
        start = time.perf_counter()
        audios = model.generate(text=batch_texts, num_step=num_step)
        torch.cuda.synchronize()
        batch_times.append((time.perf_counter() - start) * 1000)
        all_audios.extend(audios)
    
    total_time = (time.perf_counter() - total_start) * 1000
    total_audio = sum(len(a) for a in all_audios) / 24000
    num_batches = (len(texts) + batch_size - 1) // batch_size
    avg_batch_time = np.mean(batch_times)
    
    return BenchmarkResult(
        strategy=f"batch_{batch_size}",
        total_time_ms=total_time,
        total_audio_s=total_audio,
        throughput=total_audio / (total_time / 1000),
        avg_latency_ms=total_time / len(texts),
        batch_size=batch_size
    )


def benchmark_chunked_generation(model, texts: List[str], chunk_size: int = 4, num_step: int = 8):
    """
    Chunked generation: process in smaller batches continuously.
    
    Reduces memory pressure and enables streaming output.
    """
    logger.info(f"Chunked (chunk_size={chunk_size}): {len(texts)} requests")
    
    all_audios = []
    times = []
    total_start = time.perf_counter()
    
    # Process chunks
    for i in range(0, len(texts), chunk_size):
        chunk_texts = texts[i:i+chunk_size]
        
        torch.cuda.synchronize()
        start = time.perf_counter()
        audios = model.generate(text=chunk_texts, num_step=num_step)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
        
        all_audios.extend(audios)
        
        # In production, would yield results here for streaming
    
    total_time = (time.perf_counter() - total_start) * 1000
    total_audio = sum(len(a) for a in all_audios) / 24000
    
    return {
        "strategy": f"chunked_{chunk_size}",
        "total_time_ms": total_time,
        "total_audio_s": total_audio,
        "throughput": total_audio / (total_time / 1000),
        "chunk_times_ms": times,
        "num_chunks": len(times),
    }


def simulate_streaming_ttft(model, texts: List[str], num_step: int = 8):
    """
    Simulate streaming generation with first-chunk TTFT measurement.
    
    Strategy: Generate first chunk quickly, then continue.
    """
    logger.info("Simulating streaming with chunked output")
    
    results = []
    
    for text in texts:
        # First chunk: shorter text, fewer steps
        words = text.split()
        first_chunk_words = words[:min(5, len(words))]
        first_chunk_text = " ".join(first_chunk_words)
        
        torch.cuda.synchronize()
        start = time.perf_counter()
        first_audio = model.generate(text=first_chunk_text, num_step=num_step)[0]
        torch.cuda.synchronize()
        first_ttft = (time.perf_counter() - start) * 1000
        
        results.append({
            "text": text[:50],
            "first_chunk_ttft_ms": first_ttft,
            "first_chunk_audio_s": len(first_audio) / 24000,
        })
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Batch Inference Benchmark")
    parser.add_argument("--num_requests", type=int, default=20, help="Number of requests")
    parser.add_argument("--batch_sizes", type=str, default="2,4,8", help="Batch sizes to test")
    parser.add_argument("--num_step", type=int, default=8, help="Diffusion steps")
    parser.add_argument("--output_dir", type=str, default="/home/ubuntu/autoresearch-inference/generated_samples")
    args = parser.parse_args()
    
    import sys
    sys.path.insert(0, "/home/ubuntu/OmniVoice")
    from omnivoice.models.omnivoice import OmniVoice
    
    logger.info("Loading model...")
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda", dtype=torch.float16)
    
    warmup(model)
    
    # Test texts
    test_texts = [
        "Hello, this is a test of the batch inference system.",
        "The quick brown fox jumps over the lazy dog.",
        "Testing multiple concurrent requests in batch mode.",
        "Production deployment requires high throughput.",
        "Voice synthesis optimization benchmark running.",
        "Concurrent processing improves server utilization.",
        "Batch size affects both latency and throughput.",
        "Streaming reduces time to first audio output.",
        "Chunking enables progressive result delivery.",
        "GPU memory limits maximum batch size capacity.",
    ] * (args.num_requests // 10 + 1)
    test_texts = test_texts[:args.num_requests]
    
    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    
    print("\n" + "=" * 80)
    print("BATCH INFERENCE BENCHMARK")
    print("=" * 80)
    print(f"Requests: {len(test_texts)}, num_step: {args.num_step}")
    print("=" * 80 + "\n")
    
    results = []
    
    # Sequential baseline
    seq_result = benchmark_sequential(model, test_texts, args.num_step)
    results.append(seq_result)
    print(f"Sequential: {seq_result.total_time_ms:.0f}ms, throughput: {seq_result.throughput:.2f}s/s")
    
    # Batch inference
    for bs in batch_sizes:
        batch_result = benchmark_batch(model, test_texts, bs, args.num_step)
        results.append(batch_result)
        speedup = batch_result.throughput / seq_result.throughput
        print(f"Batch {bs}: {batch_result.total_time_ms:.0f}ms, throughput: {batch_result.throughput:.2f}s/s, speedup: {speedup:.2f}x")
    
    # Chunked generation
    chunked_result = benchmark_chunked_generation(model, test_texts, chunk_size=4, num_step=args.num_step)
    print(f"Chunked: {chunked_result['total_time_ms']:.0f}ms, throughput: {chunked_result['throughput']:.2f}s/s")
    
    # Streaming TTFT
    print("\n" + "-" * 80)
    print("STREAMING TTFT SIMULATION")
    print("-" * 80)
    streaming_results = simulate_streaming_ttft(model, test_texts[:5], args.num_step)
    for r in streaming_results:
        print(f"  TTFT: {r['first_chunk_ttft_ms']:.1f}ms for {r['first_chunk_audio_s']:.2f}s audio")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"{'Strategy':<15} {'Time (ms)':<12} {'Throughput':<12} {'Speedup':<10}")
    print("-" * 80)
    for r in results:
        speedup = r.throughput / seq_result.throughput if r.strategy != "sequential" else 1.0
        print(f"{r.strategy:<15} {r.total_time_ms:<12.0f} {r.throughput:<12.2f} {speedup:<10.2f}x")
    print("=" * 80)
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    results_path = f"{args.output_dir}/batch_benchmark_results.json"
    with open(results_path, "w") as f:
        json.dump({
            "config": {
                "num_requests": len(test_texts),
                "num_step": args.num_step,
                "batch_sizes": batch_sizes,
            },
            "results": [
                {
                    "strategy": r.strategy,
                    "total_time_ms": r.total_time_ms,
                    "throughput": r.throughput,
                    "avg_latency_ms": r.avg_latency_ms,
                }
                for r in results
            ],
            "streaming_ttft": streaming_results,
        }, f, indent=2)
    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
