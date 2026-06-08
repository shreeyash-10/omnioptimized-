#!/usr/bin/env python3
"""
CUDA Graphs optimization for OmniVoice.

CUDA Graphs reduce CPU overhead by recording and replaying GPU operations.
Useful when:
- Model has fixed input shapes
- Repeated inference with same batch size
- Latency-sensitive serving

Expected improvement: 10-30% reduction in CPU overhead.
"""

import argparse
import logging
import time

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


class CUDAGraphWrapper:
    """
    Wraps a model with CUDA Graphs for faster inference.
    
    Limitation: Input shapes must be fixed after graph capture.
    """
    
    def __init__(self, model, max_input_len: int = 512):
        """
        Args:
            model: OmniVoice model
            max_input_len: Maximum input sequence length (for graph capture)
        """
        self.model = model
        self.max_input_len = max_input_len
        self.graph = None
        self.static_input_ids = None
        self.static_audio_mask = None
        self.static_attention_mask = None
        self.static_output = None
    
    def capture_graph(self, batch_size: int = 1, input_len: int = None):
        """
        Capture CUDA graph for specific input shape.
        
        Must be called before inference with graphs.
        """
        if input_len is None:
            input_len = self.max_input_len
        
        logger.info(f"Capturing CUDA graph for batch_size={batch_size}, input_len={input_len}")
        
        self.model.eval()
        
        C = self.model.config.num_audio_codebook
        device = self.model.device
        
        self.static_input_ids = torch.randint(
            0, 1025, (2 * batch_size, C, input_len), device=device, dtype=torch.long
        )
        self.static_audio_mask = torch.zeros(
            (2 * batch_size, input_len), dtype=torch.bool, device=device
        )
        self.static_audio_mask[:, -input_len//2:] = True
        self.static_attention_mask = torch.ones(
            (2 * batch_size, 1, input_len, input_len), dtype=torch.bool, device=device
        )
        
        self.graph = torch.cuda.CUDAGraph()
        
        with torch.cuda.graph(self.graph):
            self.static_output = self.model(
                input_ids=self.static_input_ids,
                audio_mask=self.static_audio_mask,
                attention_mask=self.static_attention_mask,
            ).logits
        
        logger.info("CUDA graph captured successfully")
        return self
    
    def forward_graph(self):
        """Execute captured graph."""
        self.graph.replay()
        return self.static_output
    
    def is_captured(self) -> bool:
        return self.graph is not None


def benchmark_cuda_graphs(model, num_runs: int = 20, warmup: int = 5):
    """
    Benchmark model with and without CUDA Graphs.
    
    Note: CUDA Graphs on OmniVoice is tricky because:
    1. Input shapes vary per request (different text/audio lengths)
    2. Diffusion loop has dynamic unmasking
    3. Best suited for fixed-shape batched inference
    """
    device = model.device
    
    C = model.config.num_audio_codebook
    batch_size = 1
    input_len = 256
    
    input_ids = torch.randint(0, 1025, (2 * batch_size, C, input_len), device=device, dtype=torch.long)
    audio_mask = torch.zeros((2 * batch_size, input_len), dtype=torch.bool, device=device)
    audio_mask[:, -input_len//2:] = True
    attention_mask = torch.ones((2 * batch_size, 1, input_len, input_len), dtype=torch.bool, device=device)
    
    logger.info("Warming up...")
    for _ in range(warmup):
        _ = model(input_ids=input_ids, audio_mask=audio_mask, attention_mask=attention_mask)
    torch.cuda.synchronize()
    
    logger.info("Benchmarking without CUDA Graphs...")
    times_normal = []
    for _ in range(num_runs):
        start = time.perf_counter()
        output = model(input_ids=input_ids, audio_mask=audio_mask, attention_mask=attention_mask)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        times_normal.append(elapsed)
    
    logger.info(f"Normal forward: {np.mean(times_normal):.2f}ms ± {np.std(times_normal):.2f}ms")
    
    logger.info("Capturing CUDA Graph...")
    g = torch.cuda.CUDAGraph()
    static_output = None
    
    with torch.cuda.graph(g):
        static_output = model(
            input_ids=input_ids,
            audio_mask=audio_mask,
            attention_mask=attention_mask,
        ).logits
    
    logger.info("Benchmarking with CUDA Graphs...")
    times_graph = []
    for _ in range(num_runs):
        start = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        times_graph.append(elapsed)
    
    logger.info(f"CUDA Graphs forward: {np.mean(times_graph):.2f}ms ± {np.std(times_graph):.2f}ms")
    
    speedup = np.mean(times_normal) / np.mean(times_graph)
    logger.info(f"Speedup: {speedup:.2f}x")
    
    return {
        "normal_ms": np.mean(times_normal),
        "graph_ms": np.mean(times_graph),
        "speedup": speedup,
    }


def main():
    parser = argparse.ArgumentParser(description="CUDA Graphs Benchmark")
    parser.add_argument("--model", default="k2-fsa/OmniVoice", help="Model path")
    parser.add_argument("--num_runs", type=int, default=20, help="Number of benchmark runs")
    args = parser.parse_args()
    
    from omnivoice.models.omnivoice import OmniVoice
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        logger.error("CUDA Graphs require GPU")
        return
    
    logger.info(f"Loading model on {device}...")
    model = OmniVoice.from_pretrained(args.model, device_map=device, dtype=torch.float16)
    
    results = benchmark_cuda_graphs(model, num_runs=args.num_runs)
    
    print("\n" + "=" * 60)
    print("CUDA GRAPHS BENCHMARK RESULTS")
    print("=" * 60)
    print(f"Normal forward:  {results['normal_ms']:.2f}ms")
    print(f"CUDA Graphs:     {results['graph_ms']:.2f}ms")
    print(f"Speedup:          {results['speedup']:.2f}x")
    print("=" * 60)
    
    import json
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
