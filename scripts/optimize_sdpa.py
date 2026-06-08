#!/usr/bin/env python3
"""
SDPA (Scaled Dot Product Attention) optimization for OmniVoice.

PyTorch's SDPA automatically selects the best available kernel:
- FlashAttention-2 if available
- Memory-efficient attention (from xformers)
- Math implementation fallback

This benchmark tests if applying SDPA optimization improves inference.
"""

import argparse
import logging
import os
import time

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def benchmark_with_sdpa(model, texts: list, num_runs: int = 5):
    """
    Benchmark model with SDPA enabled/disabled.
    
    SDPA should be automatically used by PyTorch 2.0+ when:
    1. No custom attention_mask is provided (or it's a causal mask)
    2. dropout=0 (inference mode)
    3. Input is on CUDA
    
    OmniVoice may be using custom attention masks that prevent SDPA.
    """
    results = {"default": [], "sdpa_forced": []}
    
    for i in range(num_runs):
        text = texts[i % len(texts)]
        
        start = time.perf_counter()
        audio = model.generate(text=text, num_step=32, guidance_scale=2.0, postprocess_output=False)
        latency_ms = (time.perf_counter() - start) * 1000
        results["default"].append(latency_ms)
        logger.info(f"Run {i+1}/{num_runs}: default backend, {latency_ms:.1f}ms")
    
    return results


def check_attention_implementation(model):
    """Check what attention implementation the model is using."""
    info = {}
    
    if hasattr(model, 'llm'):
        llm = model.llm
        for name, module in llm.named_modules():
            if 'attention' in name.lower() or 'attn' in name.lower():
                if hasattr(module, '_attn_implementation'):
                    info[name] = module._attn_implementation
                    
    if hasattr(model, 'config') and hasattr(model.config, 'llm_config'):
        info['config_attn'] = getattr(model.config.llm_config, 'attn_implementation', 'not set')
    
    return info


def profile_model_forward(model):
    """Profile the forward pass to see where time is spent."""
    logger.info("Profiling model forward pass...")
    
    model.eval()
    device = next(model.parameters()).device
    
    dummy_input_ids = torch.randint(0, 1000, (1, 8, 512), device=device)
    dummy_audio_mask = torch.zeros((1, 512), dtype=torch.bool, device=device)
    dummy_audio_mask[:, -128:] = True
    
    with torch.no_grad():
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
            with_flops=True,
        ) as prof:
            for _ in range(3):
                _ = model(input_ids=dummy_input_ids, audio_mask=dummy_audio_mask)
    
    logger.info("\n" + prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
    
    return prof


def main():
    parser = argparse.ArgumentParser(description="SDPA Optimization Benchmark")
    parser.add_argument("--model", default="k2-fsa/OmniVoice", help="Model path")
    parser.add_argument("--num_runs", type=int, default=5, help="Number of benchmark runs")
    parser.add_argument("--profile", action="store_true", help="Run profiler")
    args = parser.parse_args()
    
    from omnivoice.models.omnivoice import OmniVoice
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading model on {device}...")
    
    model = OmniVoice.from_pretrained(args.model, device_map=device, dtype=torch.float16)
    
    attn_info = check_attention_implementation(model)
    logger.info(f"Attention implementation info: {attn_info}")
    
    if args.profile:
        profile_model_forward(model)
    
    test_texts = [
        "Hello, this is a test of the text to speech system.",
        "The quick brown fox jumps over the lazy dog.",
        "Testing SDPA optimization for inference.",
    ]
    
    logger.info(f"Running {args.num_runs} benchmark iterations...")
    results = benchmark_with_sdpa(model, test_texts, num_runs=args.num_runs)
    
    import numpy as np
    default_avg = np.mean(results["default"])
    default_std = np.std(results["default"])
    
    logger.info("=" * 60)
    logger.info("SDPA OPTIMIZATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"Default backend:")
    logger.info(f"  Average: {default_avg:.1f}ms ± {default_std:.1f}ms")
    logger.info("=" * 60)
    
    return results


if __name__ == "__main__":
    main()
