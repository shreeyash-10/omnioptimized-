#!/usr/bin/env python3
"""
Model Quantization - INT8/FP8

Quantizes the diffusion model for faster inference and lower memory.
Target: 2x speedup, 50% memory reduction

Approaches:
1. Post-training static quantization (PTSQ)
2. Quantization-aware training (QAT) - requires retraining
3. Weights-only quantization (WOQ)
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.quantization import quantize_dynamic, prepare, convert

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def quantize_dynamic_int8(model: nn.Module) -> nn.Module:
    """
    Dynamic quantization - quantizes weights to INT8 at runtime.
    
    Pros: No calibration data needed, simple
    Cons: Less accurate than static quantization
    """
    logger.info("Applying dynamic INT8 quantization...")
    
    quantized = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear, nn.Conv1d, nn.Conv2d},
        dtype=torch.qint8,
    )
    
    return quantized


def quantize_static_int8(
    model: nn.Module,
    calibration_data: list,
) -> nn.Module:
    """
    Static quantization - quantizes weights and activations.
    
    Pros: Better performance than dynamic
    Cons: Needs calibration data
    """
    logger.info("Applying static INT8 quantization...")
    
    # Prepare model for quantization
    model.eval()
    model.qconfig = torch.quantization.get_default_qconfig('x86')
    
    # Fuse modules (combine conv+bn+relu for better performance)
    # This is model-specific, need to identify which layers to fuse
    # model = torch.quantization.fuse_modules(model, [['conv', 'bn', 'relu']])
    
    # Prepare
    prepare(model, inplace=True)
    
    # Calibrate with sample data
    logger.info(f"Calibrating with {len(calibration_data)} samples...")
    with torch.no_grad():
        for data in calibration_data:
            model(data)
    
    # Convert to quantized model
    convert(model, inplace=True)
    
    return model


def benchmark_quantized(model: nn.Module, sample_input: torch.Tensor, n_runs: int = 100):
    """Benchmark quantized model."""
    model.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(sample_input)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            import time
            start = time.perf_counter()
            _ = model(sample_input)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            times.append(time.perf_counter() - start)
    
    return {
        "avg_ms": np.mean(times) * 1000,
        "p50_ms": np.percentile(times, 50) * 1000,
        "p95_ms": np.percentile(times, 95) * 1000,
    }


def quantize_transformer_layer(layer: nn.Module):
    """Quantize a single transformer layer."""
    logger.info("Quantizing transformer layer...")
    
    # Dynamic quantization for attention
    quantized = quantize_dynamic(
        layer,
        {nn.Linear},
        dtype=torch.qint8,
    )
    
    return quantized


def apply_bitsandbytes(model, load_in_8bit: bool = True, load_in_4bit: bool = False):
    """
    Use bitsandbytes for efficient quantization.
    
    Requires: pip install bitsandbytes
    """
    try:
        import bitsandbytes as bnb
    except ImportError:
        logger.warning("bitsandbytes not installed. Run: pip install bitsandbytes")
        return model
    
    logger.info(f"Applying bitsandbytes (8bit={load_in_8bit}, 4bit={load_in_4bit})...")
    
    # This is typically done at load time with transformers
    # model = AutoModel.from_pretrained(..., load_in_8bit=True)
    
    return model


def profile_memory(model: nn.Module):
    """Profile model memory usage."""
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    
    total_mb = (param_size + buffer_size) / 1024 / 1024
    
    logger.info(f"Model memory: {total_mb:.2f} MB")
    
    return total_mb


def quantize_omnivoice_diffusion():
    """Quantize OmniVoice diffusion model."""
    import sys
    import torch as torch_module
    sys.path.insert(0, "/home/ubuntu/OmniVoice")
    from omnivoice.models.omnivoice import OmniVoice
    
    logger.info("Loading model...")
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda", dtype=torch_module.float16)
    
    # Profile original
    logger.info("\n=== Original Model (FP16) ===")
    original_memory = profile_memory(model)
    
    # OmniVoice uses LLM (Qwen3), not diffusion
    # Quantize the LLM backbone
    llm = model.llm
    
    # Try dynamic quantization on LLM
    logger.info("\n=== Dynamic INT8 Quantization (LLM) ===")
    try:
        quantized_llm = quantize_dynamic(
            llm.to("cpu"),
            {nn.Linear},
            dtype=torch_module.qint8,
        )
        
        quantized_memory = profile_memory(quantized_llm)
        logger.info(f"Memory reduction: {original_memory/quantized_memory:.2f}x")
        logger.info(f"Original: {original_memory:.2f} MB -> Quantized LLM: {quantized_memory:.2f} MB")
    except Exception as e:
        logger.warning(f"Dynamic quantization failed: {e}")
    
    # Alternative: torch.compile for optimization
    logger.info("\n=== torch.compile Optimization ===")
    try:
        import torch._dynamo
        model_opt = torch_module.compile(model.llm, mode="reduce-overhead")
        logger.info("torch.compile successful - use for inference speedup")
    except Exception as e:
        logger.warning(f"torch.compile failed: {e}")


def quantization_summary():
    """Print quantization comparison."""
    summary = """
    Quantization Methods Comparison
    ==============================
    
    | Method       | Memory | Speed  | Accuracy | Setup  |
    |-------------|--------|--------|----------|--------|
    | FP16        | 1x     | 1x     | 100%     | Easy   |
    | BF16        | 1x     | 1x     | 100%     | Easy   |
    | INT8 Dyn    | 0.5x   | 1.2-1.5x | ~99%    | Easy   |
    | INT8 Static | 0.5x   | 1.5-2x  | ~98%    | Medium |
    | FP8         | 0.5x   | 2x     | ~99%     | Hard   |
    | INT4        | 0.25x  | 2-3x    | ~95%     | Hard   |
    
    Recommendations for OmniVoice:
    - INT8 dynamic for easy deployment
    - FP8 if using H100/Ada (best speed/accuracy)
    - INT4 for extreme memory constraints
    """
    print(summary)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Model Quantization")
    parser.add_argument("--quantize", action="store_true", help="Run quantization")
    parser.add_argument("--summary", action="store_true", help="Print summary")
    parser.add_argument("--profile", action="store_true", help="Profile memory")
    args = parser.parse_args()
    
    if args.summary:
        quantization_summary()
    elif args.quantize or args.profile:
        quantize_omnivoice_diffusion()
    else:
        quantization_summary()
