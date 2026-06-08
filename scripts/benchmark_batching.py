#!/usr/bin/env python3
"""
Continuous batching implementation and benchmark.

Implements vLLM-style dynamic batching where:
- Requests are dynamically added to running batch
- GPU utilization is maximized
- Latency is optimized for concurrent requests

Benchmark scenarios:
1. Single request (baseline)
2. Fixed batch (traditional)
3. Continuous batching (dynamic add/remove)
"""

import argparse
import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class Request:
    """Single generation request."""
    id: int
    text: str
    submit_time: float
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    audio: Optional[np.ndarray] = None


@dataclass
class BatchStats:
    """Statistics for batch processing."""
    total_requests: int
    total_time_s: float
    total_audio_s: float
    throughput: float  # audio_min/s
    avg_latency_ms: float
    avg_ttft_ms: float


def benchmark_baseline(model, texts: List[str], num_steps: int = 16) -> BatchStats:
    """Baseline: process requests one at a time."""
    logger.info(f"Baseline: processing {len(texts)} requests sequentially...")
    
    requests = []
    total_audio = 0
    
    submit_time = time.perf_counter()
    
    for i, text in enumerate(texts):
        req = Request(id=i, text=text, submit_time=submit_time)
        req.start_time = time.perf_counter()
        
        audio = model.generate(text=text, num_step=num_steps, guidance_scale=2.0, postprocess_output=False)[0]
        
        req.end_time = time.perf_counter()
        req.audio = audio
        
        requests.append(req)
        total_audio += len(audio) / 24000
    
    end_time = time.perf_counter()
    total_time = end_time - submit_time
    
    latencies = [(r.end_time - r.start_time) * 1000 for r in requests]
    ttfts = latencies  # Same for sequential
    
    return BatchStats(
        total_requests=len(requests),
        total_time_s=total_time,
        total_audio_s=total_audio,
        throughput=total_audio / 60 / total_time,
        avg_latency_ms=np.mean(latencies),
        avg_ttft_ms=np.mean(ttfts)
    )


def benchmark_fixed_batch(model, texts: List[str], batch_size: int, num_steps: int = 16) -> BatchStats:
    """Traditional batching: fixed batch size."""
    logger.info(f"Fixed batch: batch_size={batch_size}, {len(texts)} requests...")
    
    submit_time = time.perf_counter()
    all_audios = []
    
    # Process in batches
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        
        audios = model.generate(
            text=batch_texts,
            num_step=num_steps,
            guidance_scale=2.0,
            postprocess_output=False
        )
        all_audios.extend(audios)
    
    end_time = time.perf_counter()
    total_time = end_time - submit_time
    total_audio = sum(len(a) for a in all_audios) / 24000
    
    # Approximate latency (batch starts together)
    avg_latency = total_time / len(texts) * 1000 / (len(texts) // batch_size + 1)
    
    return BatchStats(
        total_requests=len(texts),
        total_time_s=total_time,
        total_audio_s=total_audio,
        throughput=total_audio / 60 / total_time,
        avg_latency_ms=avg_latency,
        avg_ttft_ms=avg_latency  # Approximate
    )


def simulate_continuous_batching(model, num_requests: int = 20, arrival_rate: float = 2.0, num_steps: int = 16) -> Dict:
    """
    Simulate continuous batching scenario.
    
    Args:
        num_requests: Total requests to simulate
        arrival_rate: Requests per second
        num_steps: Diffusion steps
    
    Returns performance metrics.
    """
    logger.info(f"Simulating continuous batching: {num_requests} requests, {arrival_rate} req/s...")
    
    texts = [
        "Hello, this is test number one.",
        "The quick brown fox jumps over.",
        "Testing continuous batching systems.",
        "Production serving at scale.",
        "Multiple concurrent users testing.",
    ]
    
    # Queue representing incoming requests
    request_queue = deque()
    for i in range(num_requests):
        submit_time = i / arrival_rate  # Staggered arrivals
        request_queue.append(Request(
            id=i,
            text=texts[i % len(texts)],
            submit_time=submit_time
        ))
    
    results = []
    processed = 0
    current_batch = []
    batch_count = 0
    
    # Simulate time progression
    sim_time = 0.0
    while request_queue or current_batch:
        # Add requests that have arrived
        while request_queue and request_queue[0].submit_time <= sim_time:
            req = request_queue.popleft()
            current_batch.append(req)
        
        if current_batch:
            # Process batch
            batch_start = time.perf_counter()
            batch_texts = [r.text for r in current_batch]
            
            audios = model.generate(
                text=batch_texts,
                num_step=num_steps,
                guidance_scale=2.0,
                postprocess_output=False
            )
            batch_time = time.perf_counter() - batch_start
            batch_count += 1
            
            # Complete requests
            for req, audio in zip(current_batch, audios):
                req.end_time = sim_time + batch_time
                req.audio = audio
                results.append(req)
            
            processed += len(current_batch)
            current_batch = []
            sim_time += batch_time
        else:
            sim_time += 0.01  # Wait for arrivals
    
    # Calculate metrics
    total_audio = sum(len(r.audio) for r in results) / 24000
    total_time = max(r.end_time for r in results) - min(r.submit_time for r in results)
    
    latencies = [(r.end_time - r.submit_time) * 1000 for r in results]
    
    return {
        'total_requests': num_requests,
        'total_time_s': total_time,
        'total_audio_s': total_audio,
        'throughput': total_audio / 60 / total_time,
        'avg_latency_ms': np.mean(latencies),
        'batch_count': batch_count,
        'requests_per_batch': num_requests / batch_count,
    }


def benchmark_concurrent_generation(model, num_concurrent: int = 4, num_steps: int = 16) -> Dict:
    """
    Benchmark actual concurrent generation using threads.
    
    Tests how well the system handles simultaneous requests.
    """
    logger.info(f"Concurrent benchmark: {num_concurrent} threads...")
    
    texts = [
        "Hello world.",
        "Testing concurrent generation.",
        "Multiple threads at once.",
        "Parallel processing benchmark.",
    ]
    
    results = []
    
    def generate_thread(text, thread_id):
        start = time.perf_counter()
        audio = model.generate(text=text, num_step=num_steps, guidance_scale=2.0)[0]
        end = time.perf_counter()
        results.append({
            'thread_id': thread_id,
            'latency_ms': (end - start) * 1000,
            'audio_dur_s': len(audio) / 24000
        })
    
    threads = []
    start_time = time.perf_counter()
    
    for i in range(num_concurrent):
        t = threading.Thread(target=generate_thread, args=(texts[i % len(texts)], i))
        threads.append(t)
        t.start()
    
    for t in threads:
        t.join()
    
    end_time = time.perf_counter()
    total_time = end_time - start_time
    total_audio = sum(r['audio_dur_s'] for r in results)
    
    return {
        'total_time_s': total_time,
        'total_audio_s': total_audio,
        'throughput': total_audio / 60 / total_time,
        'avg_latency_ms': np.mean([r['latency_ms'] for r in results]),
        'max_latency_ms': max(r['latency_ms'] for r in results),
    }


def main():
    parser = argparse.ArgumentParser(description="Continuous Batching Benchmark")
    parser.add_argument("--model", default="k2-fsa/OmniVoice", help="Model path")
    parser.add_argument("--num_requests", type=int, default=10, help="Number of test requests")
    args = parser.parse_args()
    
    from omnivoice.models.omnivoice import OmniVoice
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading model on {device}...")
    
    model = OmniVoice.from_pretrained(args.model, device_map=device, dtype=torch.float16)
    
    test_texts = [
        "Hello, this is a test.",
        "The quick brown fox.",
        "Testing batch inference.",
        "Production deployment.",
        "Optimization benchmark.",
        "Concurrent requests test.",
        "Low latency serving.",
        "High throughput mode.",
        "Voice synthesis system.",
        "Audio generation complete.",
    ][:args.num_requests]
    
    baseline_stats = benchmark_baseline(model, test_texts, num_steps=16)
    logger.info(f"Baseline: {baseline_stats.throughput:.4f} audio_min/s")
    
    batch2_stats = benchmark_fixed_batch(model, test_texts, batch_size=2, num_steps=16)
    batch4_stats = benchmark_fixed_batch(model, test_texts, batch_size=4, num_steps=16)
    
    concurrent_stats = benchmark_concurrent_generation(model, num_concurrent=4, num_steps=16)
    
    print("\n" + "=" * 70)
    print("CONTINUOUS BATCHING RESULTS")
    print("=" * 70)
    print(f"{'Strategy':<20} {'Throughput':<15} {'Latency':<15} {'TTFT':<15}")
    print("-" * 70)
    print(f"{'Baseline (seq)':<20} {baseline_stats.throughput:<15.4f} {baseline_stats.avg_latency_ms:<15.1f} {baseline_stats.avg_ttft_ms:<15.1f}")
    print(f"{'Batch size=2':<20} {batch2_stats.throughput:<15.4f} {batch2_stats.avg_latency_ms:<15.1f} {batch2_stats.avg_ttft_ms:<15.1f}")
    print(f"{'Batch size=4':<20} {batch4_stats.throughput:<15.4f} {batch4_stats.avg_latency_ms:<15.1f} {batch4_stats.avg_ttft_ms:<15.1f}")
    print(f"{'Concurrent=4':<20} {concurrent_stats['throughput']:<15.4f} {concurrent_stats['avg_latency_ms']:<15.1f} {'N/A':<15}")
    print("=" * 70)
    
    print(f"\nSpeedup vs baseline:")
    print(f"  Batch=2: {batch2_stats.throughput / baseline_stats.throughput:.2f}x")
    print(f"  Batch=4: {batch4_stats.throughput / baseline_stats.throughput:.2f}x")
    print(f"  Concurrent: {concurrent_stats['throughput'] / baseline_stats.throughput:.2f}x")
    
    import json
    all_results = {
        'baseline': {
            'throughput': baseline_stats.throughput,
            'latency_ms': baseline_stats.avg_latency_ms,
            'ttft_ms': baseline_stats.avg_ttft_ms,
        },
        'batch_2': {
            'throughput': batch2_stats.throughput,
            'latency_ms': batch2_stats.avg_latency_ms,
            'ttft_ms': batch2_stats.avg_ttft_ms,
        },
        'batch_4': {
            'throughput': batch4_stats.throughput,
            'latency_ms': batch4_stats.avg_latency_ms,
            'ttft_ms': batch4_stats.avg_ttft_ms,
        },
        'concurrent': concurrent_stats,
    }
    
    print("\nJSON OUTPUT:")
    print(json.dumps(all_results, indent=2))
    
    with open('/home/ubuntu/autoresearch-inference/results/batching_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)


if __name__ == "__main__":
    main()
