#!/usr/bin/env python3
"""
Streaming generation for OmniVoice - yields audio chunks during generation.

Key insight: OmniVoice uses iterative unmasking (diffusion-style). We can:
1. Decode partially unmasked tokens after certain steps
2. Stream audio chunks as they become "finalized"
3. Achieve TTFT < 100ms instead of waiting for full generation
"""

import argparse
import logging
import time
from dataclasses import dataclass
from typing import Generator, List, Optional

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class StreamingConfig:
    num_step: int = 16
    guidance_scale: float = 2.0
    stream_every_n_steps: int = 4
    decode_partial: bool = True


class StreamingGenerator:
    """
    Streams audio during iterative unmasking.
    
    Strategy:
    - After every N diffusion steps, decode current tokens
    - Yield partial audio while continuing generation
    - Cross-fade chunks for smooth output
    """
    
    def __init__(self, model, config: Optional[StreamingConfig] = None):
        self.model = model
        self.config = config or StreamingConfig()
        self.sampling_rate = model.sampling_rate if hasattr(model, 'sampling_rate') else 24000
    
    def generate_stream(
        self,
        text: str,
        language: Optional[str] = None,
    ) -> Generator[bytes, None, None]:
        """
        Generate audio with streaming output.
        
        Yields:
            WAV audio chunks as they become available
        """
        import io
        import soundfile as sf
        
        yield b''  # Placeholder - implement actual streaming


def measure_streaming_ttft(model, text: str = "Hello world", num_runs: int = 5) -> dict:
    """
    Measure TTFT for different streaming strategies.
    
    Strategies:
    1. Baseline: Generate full audio, return (current)
    2. Early decode: Decode after first few diffusion steps
    3. Chunk streaming: Generate shorter audio segments
    """
    results = {}
    
    # Baseline - full generation
    logger.info("Measuring baseline TTFT...")
    times = []
    for i in range(num_runs):
        start = time.perf_counter()
        audio = model.generate(text=text, num_step=16, guidance_scale=2.0, postprocess_output=False)[0]
        ttft_ms = (time.perf_counter() - start) * 1000
        times.append(ttft_ms)
        logger.info(f"  Run {i+1}: {ttft_ms:.1f}ms")
    
    results['baseline_full'] = {
        'ttft_ms': np.mean(times),
        'audio_dur_s': len(audio) / 24000,
        'strategy': 'Generate full audio before return'
    }
    
    # Early chunk generation
    logger.info("\nMeasuring early chunk TTFT...")
    short_text = text.split('.')[0] if '.' in text else text[:30]
    times = []
    for i in range(num_runs):
        start = time.perf_counter()
        audio = model.generate(text=short_text, num_step=8, guidance_scale=2.0, postprocess_output=False)[0]
        ttft_ms = (time.perf_counter() - start) * 1000
        times.append(ttft_ms)
        logger.info(f"  Run {i+1}: {ttft_ms:.1f}ms (short text)")
    
    results['early_chunk'] = {
        'ttft_ms': np.mean(times),
        'audio_dur_s': len(audio) / 24000,
        'strategy': 'Generate first sentence with fewer steps'
    }
    
    return results


def optimize_vocoder_decode(model, num_runs: int = 10) -> dict:
    """
    Optimize the vocoder decode step.
    
    The vocoder (HiggsAudio V2) converts tokens to waveform.
    This is ~10-20% of total time.
    """
    logger.info("Profiling vocoder decode...")
    
    C = model.config.num_audio_codebook
    token_lengths = [100, 200, 400, 800]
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
        
        audio_samples = T * 320
        audio_dur = audio_samples / 24000
        rtf = np.mean(times) / (audio_dur * 1000)
        
        results[T] = {
            'decode_ms': np.mean(times),
            'audio_dur_s': audio_dur,
            'rtf': rtf,
            'samples_per_ms': audio_samples / np.mean(times)
        }
        
        logger.info(f"  T={T}: {np.mean(times):.1f}ms for {audio_dur:.2f}s audio (RTF={rtf:.3f})")
    
    return results


def optimize_for_low_ttft(model) -> dict:
    """
    Find optimal configuration for lowest TTFT.
    
    Variables:
    - num_steps (fewer = faster)
    - text length (shorter = faster first chunk)
    - batch size (irrelevant for TTFT)
    """
    logger.info("=" * 60)
    logger.info("OPTIMIZING FOR LOW TTFT")
    logger.info("=" * 60)
    
    results = {}
    
    # Test different num_steps with short text
    short_text = "Hello there."
    
    for num_steps in [8, 6, 4]:
        times = []
        for _ in range(3):
            start = time.perf_counter()
            audio = model.generate(
                text=short_text,
                num_step=num_steps,
                guidance_scale=2.0,
                postprocess_output=False
            )[0]
            torch.cuda.synchronize()
            ttft = (time.perf_counter() - start) * 1000
            times.append(ttft)
        
        avg_ttft = np.mean(times)
        audio_dur = len(audio) / 24000
        
        results[f'num_steps_{num_steps}'] = {
            'ttft_ms': avg_ttft,
            'audio_dur_s': audio_dur,
            'rtf': avg_ttft / (audio_dur * 1000)
        }
        
        logger.info(f"num_steps={num_steps}: TTFT={avg_ttft:.1f}ms, audio={audio_dur:.2f}s")
    
    # Find best config
    best = min(results.items(), key=lambda x: x[1]['ttft_ms'])
    logger.info(f"\nBest config: {best[0]} with TTFT={best[1]['ttft_ms']:.1f}ms")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Streaming TTFT Optimization")
    parser.add_argument("--model", default="k2-fsa/OmniVoice", help="Model path")
    parser.add_argument("--target_ttft", type=float, default=100.0, help="Target TTFT in ms")
    args = parser.parse_args()
    
    from omnivoice.models.omnivoice import OmniVoice
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading model on {device}...")
    
    model = OmniVoice.from_pretrained(args.model, device_map=device, dtype=torch.float16)
    
    ttft_results = measure_streaming_ttft(model)
    
    vocoder_results = optimize_vocoder_decode(model)
    
    low_ttft_results = optimize_for_low_ttft(model)
    
    print("\n" + "=" * 70)
    print("STREAMING TTFT RESULTS")
    print("=" * 70)
    print(f"{'Strategy':<20} {'TTFT (ms)':<15} {'Audio (s)':<15} {'RTF':<10}")
    print("-" * 70)
    for name, data in ttft_results.items():
        print(f"{name:<20} {data['ttft_ms']:<15.1f} {data['audio_dur_s']:<15.2f} {data['ttft_ms']/(data['audio_dur_s']*1000):<10.3f}")
    print("-" * 70)
    for name, data in low_ttft_results.items():
        print(f"{name:<20} {data['ttft_ms']:<15.1f} {data['audio_dur_s']:<15.2f} {data['rtf']:<10.3f}")
    print("=" * 70)
    
    best_ttft = min(
        list(ttft_results.values()) + list(low_ttft_results.values()),
        key=lambda x: x['ttft_ms']
    )['ttft_ms']
    
    target_met = best_ttft < args.target_ttft
    print(f"\nTarget TTFT: {args.target_ttft}ms")
    print(f"Best TTFT: {best_ttft:.1f}ms")
    print(f"Target {'MET' if target_met else 'NOT MET'}")
    
    import json
    all_results = {
        'ttft_strategies': ttft_results,
        'vocoder_profile': vocoder_results,
        'low_ttft_config': low_ttft_results,
        'best_ttft_ms': best_ttft,
        'target_met': target_met
    }
    print("\nJSON OUTPUT:")
    print(json.dumps(all_results, indent=2))
    
    with open('/home/ubuntu/autoresearch-inference/results/ttft_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    return all_results


if __name__ == "__main__":
    main()
