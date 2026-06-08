#!/usr/bin/env python3
"""
Benchmark harness for OmniVoice inference optimization.

Measures:
- TTFT (Time to First Token/Chunk): ms
- Throughput: audio minutes per second
- RTF (Real-Time Factor): generation_time / audio_duration
- GPU Utilization: %
- VRAM: peak memory in GB
- Latency: total generation time in ms

Usage:
    python benchmark.py --model k2-fsa/OmniVoice --num_samples 50
"""

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import List, Optional

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False
    logger.warning("pynvml not available, GPU metrics will be approximate")

SAMPLING_RATE = 24000


@dataclass
class BenchmarkResult:
    timestamp: str
    ttft_ms: float
    throughput: float
    rtf: float
    gpu_util: float
    vram_gb: float
    latency_ms: float
    score: float
    status: str
    description: str


def get_gpu_info() -> tuple[float, float]:
    """Get current GPU utilization and memory usage."""
    if not NVML_AVAILABLE:
        return 0.0, 0.0
    
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        gpu_util = float(util.gpu)
        vram_mb = mem.used / (1024 * 1024)
        return gpu_util, vram_mb / 1024
    except Exception as e:
        logger.warning(f"Failed to get GPU info: {e}")
        return 0.0, 0.0


def measure_ttft(model, text: str, ref_audio=None, ref_text=None) -> float:
    """
    Measure Time to First Token/Chunk.
    
    For TTS, this is time until first audio chunk is available.
    Currently OmniVoice generates full audio before returning,
    so TTFT = full latency. This is what we want to optimize.
    """
    start = time.perf_counter()
    
    _ = model.generate(
        text=text,
        ref_audio=ref_audio,
        ref_text=ref_text,
        num_step=32,
        guidance_scale=2.0,
    )
    
    ttft_ms = (time.perf_counter() - start) * 1000
    return ttft_ms


def run_benchmark(
    model_name: str = "k2-fsa/OmniVoice",
    num_samples: int = 20,
    output_file: str = None,
    description: str = "",
) -> BenchmarkResult:
    """
    Run benchmark suite.
    
    Args:
        model_name: HuggingFace model name or local path
        num_samples: Number of samples to generate
        output_file: Optional path to save detailed results
        description: Experiment description for logging
    
    Returns:
        BenchmarkResult with all metrics
    """
    logger.info(f"Loading model from {model_name}...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        logger.warning("No GPU detected, running on CPU (will be slow)")
    
    from omnivoice.models.omnivoice import OmniVoice
    
    load_start = time.perf_counter()
    model = OmniVoice.from_pretrained(model_name, device_map=device, dtype=torch.float16)
    load_time = time.perf_counter() - load_start
    logger.info(f"Model loaded in {load_time:.2f}s")
    
    test_texts = [
        "Hello, this is a test of the text to speech system.",
        "The quick brown fox jumps over the lazy dog.",
        "Inference optimization can dramatically improve throughput.",
        "Production serving requires low latency and high efficiency.",
        "OmniVoice supports multiple languages and voice cloning.",
    ]
    
    if num_samples > len(test_texts):
        test_texts = test_texts * (num_samples // len(test_texts) + 1)
    test_texts = test_texts[:num_samples]
    
    ttfts = []
    latencies = []
    audio_durations = []
    gpu_utils = []
    vram_peaks = []
    
    model_vram_gb = 0.0
    if NVML_AVAILABLE:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            model_vram_gb = mem.used / (1024**3)
            logger.info(f"Model VRAM: {model_vram_gb:.2f} GB")
        except:
            pass
    
    logger.info(f"Running benchmark with {num_samples} samples...")
    
    for i, text in enumerate(test_texts):
        logger.info(f"Sample {i+1}/{num_samples}: {text[:50]}...")
        
        _, vram_before = get_gpu_info()
        
        start = time.perf_counter()
        try:
            audio = model.generate(
                text=text,
                num_step=32,
                guidance_scale=2.0,
                postprocess_output=False,
            )[0]
            latency_ms = (time.perf_counter() - start) * 1000
            
            audio_duration = len(audio) / SAMPLING_RATE
            
            gpu_util, vram_after = get_gpu_info()
            
            ttfts.append(latency_ms)
            latencies.append(latency_ms)
            audio_durations.append(audio_duration)
            gpu_utils.append(gpu_util)
            vram_peaks.append(vram_after)
            
            logger.info(
                f"  Latency: {latency_ms:.1f}ms, "
                f"Audio: {audio_duration:.2f}s, "
                f"RTF: {latency_ms/1000/audio_duration:.4f}"
            )
            
        except Exception as e:
            logger.error(f"Sample {i+1} failed: {e}")
            ttfts.append(float("inf"))
            latencies.append(float("inf"))
            audio_durations.append(0.0)
            gpu_utils.append(0.0)
            vram_peaks.append(0.0)
    
    valid_ttfts = [t for t in ttfts if t != float("inf")]
    valid_latencies = latencies
    valid_audio = [d for d in audio_durations if d > 0]
    
    if not valid_ttfts:
        logger.error("All samples failed!")
        return BenchmarkResult(
            timestamp=datetime.now().isoformat(),
            ttft_ms=0.0,
            throughput=0.0,
            rtf=999.0,
            gpu_util=0.0,
            vram_gb=0.0,
            latency_ms=0.0,
            score=-1.0,
            status="crash",
            description=description,
        )
    
    avg_ttft_ms = np.mean(valid_ttfts)
    total_audio_min = sum(valid_audio) / 60
    total_gen_time = sum(valid_latencies) / 1000
    throughput = total_audio_min / total_gen_time if total_gen_time > 0 else 0.0
    avg_rtf = sum(l/1000 for l, d in zip(valid_latencies, valid_audio) if d > 0) / sum(valid_audio) if valid_audio else 999.0
    avg_gpu_util = np.mean(gpu_utils) if gpu_utils else 0.0
    peak_vram_gb = max(vram_peaks) if vram_peaks else model_vram_gb
    
    score = calculate_score(throughput, avg_gpu_util, avg_ttft_ms, avg_rtf)
    
    result = BenchmarkResult(
        timestamp=datetime.now().isoformat(),
        ttft_ms=round(avg_ttft_ms, 2),
        throughput=round(throughput, 4),
        rtf=round(avg_rtf, 4),
        gpu_util=round(avg_gpu_util, 1),
        vram_gb=round(peak_vram_gb, 2),
        latency_ms=round(np.mean(valid_latencies), 2),
        score=round(score, 4),
        status="success",
        description=description,
    )
    
    logger.info("=" * 60)
    logger.info("BENCHMARK RESULTS")
    logger.info("=" * 60)
    logger.info(f"TTFT:          {result.ttft_ms:.2f} ms")
    logger.info(f"Throughput:    {result.throughput:.4f} audio_min/sec")
    logger.info(f"RTF:           {result.rtf:.4f}")
    logger.info(f"GPU Util:      {result.gpu_util:.1f}%")
    logger.info(f"VRAM:          {result.vram_gb:.2f} GB")
    logger.info(f"Latency:       {result.latency_ms:.2f} ms")
    logger.info(f"Score:         {result.score:.4f}")
    logger.info("=" * 60)
    
    if output_file:
        with open(output_file, "w") as f:
            json.dump(asdict(result), f, indent=2)
        logger.info(f"Results saved to {output_file}")
    
    return result


def calculate_score(
    throughput: float, gpu_util: float, ttft_ms: float, rtf: float
) -> float:
    """
    Calculate weighted score.
    
    Higher is better. We normalize components:
    - throughput: higher is better
    - gpu_util: higher is better  
    - ttft: lower is better (negated)
    - rtf: lower is better (negated)
    
    For now, use simple formula without full normalization:
    score = throughput * 60 + gpu_util * 0.5 - ttft_ms * 0.001 - rtf * 10
    """
    score = (
        throughput * 60
        + gpu_util * 0.5
        - ttft_ms * 0.001
        - rtf * 10
    )
    return max(score, -10.0)


def get_parser():
    parser = argparse.ArgumentParser(description="OmniVoice Inference Benchmark")
    parser.add_argument(
        "--model",
        type=str,
        default="k2-fsa/OmniVoice",
        help="Model checkpoint path or HuggingFace repo id",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=20,
        help="Number of samples to generate for benchmark",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for detailed results",
    )
    parser.add_argument(
        "--description",
        type=str,
        default="",
        help="Experiment description",
    )
    parser.add_argument(
        "--append_results",
        action="store_true",
        help="Append results to results.tsv",
    )
    return parser


def main():
    parser = get_parser()
    args = parser.parse_args()
    
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    
    result = run_benchmark(
        model_name=args.model,
        num_samples=args.num_samples,
        output_file=args.output,
        description=args.description,
    )
    
    if args.append_results or args.description:
        results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
        os.makedirs(results_dir, exist_ok=True)
        results_file = os.path.join(results_dir, "results.tsv")
        
        header = "timestamp\tttft_ms\tthroughput\trtf\tgpu_util\tvram_gb\tlatency_ms\tscore\tstatus\tdescription\n"
        
        if not os.path.exists(results_file):
            with open(results_file, "w") as f:
                f.write(header)
        
        with open(results_file, "a") as f:
            f.write(
                f"{result.timestamp}\t"
                f"{result.ttft_ms}\t"
                f"{result.throughput}\t"
                f"{result.rtf}\t"
                f"{result.gpu_util}\t"
                f"{result.vram_gb}\t"
                f"{result.latency_ms}\t"
                f"{result.score}\t"
                f"{result.status}\t"
                f"{result.description}\n"
            )
        logger.info(f"Results appended to {results_file}")
    
    print("\n---")
    print(f"ttft_ms:          {result.ttft_ms:.2f}")
    print(f"throughput:       {result.throughput:.4f}")
    print(f"rtf:              {result.rtf:.4f}")
    print(f"gpu_util:         {result.gpu_util:.1f}")
    print(f"peak_vram_mb:     {result.vram_gb * 1024:.1f}")
    print(f"latency_ms:       {result.latency_ms:.2f}")
    print(f"score:            {result.score:.4f}")
    print("---")


if __name__ == "__main__":
    main()
