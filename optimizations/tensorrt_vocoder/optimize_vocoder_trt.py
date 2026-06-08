#!/usr/bin/env python3
"""
TensorRT Vocoder Optimization

Converts the vocoder (BigVGAN or similar) to TensorRT for faster inference.
Target: <10ms decode time (currently ~21ms)

Usage:
    python optimize_vocoder_trt.py --export
    python optimize_vocoder_trt.py --benchmark
"""

import argparse
import logging
import subprocess
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class VocoderWrapper(nn.Module):
    """Wrapper to make vocoder TensorRT-compatible."""
    
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mel: (batch, n_mels, time)
        Returns:
            audio: (batch, time * hop_size)
        """
        return self.model.decode(mel)


def export_to_onnx(model, output_path: str, sample_input: torch.Tensor):
    """Export PyTorch model to ONNX."""
    logger.info(f"Exporting model to ONNX: {output_path}")
    
    torch.onnx.export(
        model,
        (sample_input,),
        output_path,
        input_names=["mel"],
        output_names=["audio"],
        dynamic_axes={
            "mel": {0: "batch", 2: "time"},
            "audio": {0: "batch", 1: "audio_time"},
        },
        opset_version=17,
    )
    
    # Verify
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    logger.info("ONNX export verified")
    
    return output_path


def benchmark_onnx(onnx_path: str, sample_input: np.ndarray, n_runs: int = 100) -> float:
    """Benchmark ONNX model."""
    session = ort.InferenceSession(
        onnx_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    
    # Warmup
    for _ in range(10):
        _ = session.run(None, {"mel": sample_input})
    
    # Benchmark
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        _ = session.run(None, {"mel": sample_input})
        times.append(time.perf_counter() - start)
    
    avg_ms = np.mean(times) * 1000
    p50_ms = np.percentile(times, 50) * 1000
    p95_ms = np.percentile(times, 95) * 1000
    p99_ms = np.percentile(times, 99) * 1000
    
    logger.info(f"ONNX Inference (n={n_runs}):")
    logger.info(f"  Average: {avg_ms:.2f}ms")
    logger.info(f"  P50: {p50_ms:.2f}ms")
    logger.info(f"  P95: {p95_ms:.2f}ms")
    logger.info(f"  P99: {p99_ms:.2f}ms")
    
    return avg_ms


def convert_onnx_to_trt(onnx_path: str, trt_path: str, fp16: bool = True):
    """Convert ONNX to TensorRT engine using trtexec."""
    logger.info(f"Converting ONNX to TensorRT: {trt_path}")
    
    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={trt_path}",
        "--sparsity=enable",
        "--tacticSources=+CUBLAS,+CUBLASLT",
    ]
    
    if fp16:
        cmd.append("--fp16")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        logger.error(f"TensorRT conversion failed: {result.stderr}")
        raise RuntimeError("TensorRT conversion failed")
    
    logger.info("TensorRT engine created")
    return trt_path


def benchmark_pytorch(model, sample_input: torch.Tensor, n_runs: int = 100) -> float:
    """Benchmark PyTorch model."""
    model.eval()
    device = next(model.parameters()).device
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(sample_input.to(device))
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start = time.perf_counter()
            _ = model(sample_input.to(device))
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            times.append(time.perf_counter() - start)
    
    avg_ms = np.mean(times) * 1000
    p50_ms = np.percentile(times, 50) * 1000
    p95_ms = np.percentile(times, 95) * 1000
    p99_ms = np.percentile(times, 99) * 1000
    
    logger.info(f"PyTorch Inference (n={n_runs}):")
    logger.info(f"  Average: {avg_ms:.2f}ms")
    logger.info(f"  P50: {p50_ms:.2f}ms")
    logger.info(f"  P95: {p95_ms:.2f}ms")
    logger.info(f"  P99: {p99_ms:.2f}ms")
    
    return avg_ms


def profile_vocoder_latency():
    """Profile vocoder latency breakdown."""
    import sys
    sys.path.insert(0, "/home/ubuntu/OmniVoice")
    
    from omnivoice.models.omnivoice import OmniVoice
    
    logger.info("Loading model...")
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda", dtype=torch.float16)
    
    # Get vocoder
    vocoder = model.vocoder
    
    # Create sample input (simulating mel spectrogram from diffusion)
    sample_mel = torch.randn(80, 200, device="cuda", dtype=torch.float16)  # 80 mels, 200 frames
    sample_mel_batch = sample_mel.unsqueeze(0)  # Add batch dim
    
    # Warmup
    logger.info("Warming up vocoder...")
    for _ in range(10):
        with torch.no_grad():
            _ = vocoder.decode(sample_mel_batch.half())
    
    # Benchmark
    logger.info("Benchmarking vocoder decode...")
    torch.cuda.synchronize()
    
    times = []
    for _ in range(100):
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        with torch.no_grad():
            audio = vocoder.decode(sample_mel_batch.half())
        
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    
    avg_ms = np.mean(times) * 1000
    logger.info(f"\nVocoder decode latency: {avg_ms:.2f}ms (avg over 100 runs)")
    logger.info(f"  Input mel shape: {sample_mel_batch.shape}")
    logger.info(f"  Output audio shape: {audio.shape}")
    logger.info(f"  Audio duration: {audio.shape[-1] / 24000:.2f}s")
    
    return avg_ms


def main():
    parser = argparse.ArgumentParser(description="TensorRT Vocoder Optimization")
    parser.add_argument("--export", action="store_true", help="Export to ONNX and TensorRT")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark vocoder performance")
    parser.add_argument("--profile", action="store_true", help="Profile vocoder latency")
    parser.add_argument("--output-dir", default="optimizations/tensorrt_vocoder", help="Output directory")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.profile:
        profile_vocoder_latency()
        return
    
    if args.benchmark:
        profile_vocoder_latency()
        return
    
    if args.export:
        import sys
        sys.path.insert(0, "/home/ubuntu/OmniVoice")
        from omnivoice.models.omnivoice import OmniVoice
        
        logger.info("Loading OmniVoice model...")
        model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda", dtype=torch.float16)
        
        # Create vocoder wrapper
        vocoder = model.vocoder.eval()
        wrapper = VocoderWrapper(vocoder)
        
        # Sample input
        sample_mel = torch.randn(1, 80, 200, device="cuda", dtype=torch.float16)
        
        # Benchmark PyTorch
        logger.info("\n=== PyTorch Benchmark ===")
        pytorch_ms = benchmark_pytorch(wrapper, sample_mel)
        
        # Export to ONNX
        onnx_path = output_dir / "vocoder.onnx"
        wrapper.half()
        export_to_onnx(wrapper, str(onnx_path), sample_mel)
        
        # Benchmark ONNX
        logger.info("\n=== ONNX Benchmark ===")
        sample_input_np = sample_mel.cpu().numpy()
        onnx_ms = benchmark_onnx(str(onnx_path), sample_input_np)
        
        # Convert to TensorRT
        trt_path = output_dir / "vocoder.trt"
        try:
            convert_onnx_to_trt(str(onnx_path), str(trt_path), fp16=True)
            logger.info("\n=== Optimization Summary ===")
            logger.info(f"PyTorch:   {pytorch_ms:.2f}ms")
            logger.info(f"ONNX:      {onnx_ms:.2f}ms")
            logger.info(f"TensorRT:  Run with 'trtexec --loadEngine={trt_path}'")
        except Exception as e:
            logger.warning(f"TensorRT conversion requires trtexec: {e}")
            logger.info("\n=== Optimization Summary ===")
            logger.info(f"PyTorch:   {pytorch_ms:.2f}ms")
            logger.info(f"ONNX:      {onnx_ms:.2f}ms")
            logger.info(f"Speedup:   {pytorch_ms/onnx_ms:.2f}x")


if __name__ == "__main__":
    main()
