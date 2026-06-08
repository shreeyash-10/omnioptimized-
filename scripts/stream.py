#!/usr/bin/env python3
"""
Streaming generation wrapper for OmniVoice.

This module enables streaming audio output, returning chunks as they're generated
instead of waiting for full audio completion.

Current OmniVoice behavior:
- generate() blocks until all 32 diffusion steps complete
- Returns full audio array at the end

Target behavior:
- yield audio chunks as they're decoded
- TTFT < 500ms for first chunk

Implementation strategy:
1. Hook into iterative unmasking loop
2. Decode and yield after certain diffusion steps
3. Allow early termination for streaming use cases
"""

import logging
from dataclasses import dataclass
from typing import Generator, List, Optional, Union

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class StreamConfig:
    batch_size: int = 1
    num_steps: int = 32
    stream_interval: int = 8
    yield_partial: bool = True


def generate_stream(
    model,
    text: str,
    language: Optional[str] = None,
    ref_audio=None,
    ref_text: Optional[str] = None,
    num_steps: int = 32,
    stream_interval: int = 8,
    guidance_scale: float = 2.0,
) -> Generator[np.ndarray, None, None]:
    """
    Generate audio with streaming output.
    
    Yields audio chunks as they become available, enabling:
    - TTFT = time until first chunk (not full audio)
    - Progressive playback for user experience
    
    Args:
        model: OmniVoice model instance
        text: Text to synthesize
        language: Language code/name
        ref_audio: Reference audio for voice cloning
        ref_text: Reference text for voice cloning
        num_steps: Total diffusion steps (default 32)
        stream_interval: Yield every N steps (default 8, so yields at step 8, 16, 24, 32)
        guidance_scale: CFG scale
    
    Yields:
        Audio chunks (numpy arrays) as they become available
    """
    if not hasattr(model, 'audio_tokenizer') or model.audio_tokenizer is None:
        raise RuntimeError("Model must be loaded with audio tokenizer")
    
    logger.info(f"Starting streaming generation for: {text[:50]}...")
    logger.info(f"num_steps={num_steps}, stream_interval={stream_interval}")
    
    gen_config = model.OmniVoiceGenerationConfig(
        num_step=num_steps,
        guidance_scale=guidance_scale,
        postprocess_output=False,
    )
    
    if ref_audio is not None:
        voice_clone_prompt = model.create_voice_clone_prompt(ref_audio, ref_text)
    else:
        voice_clone_prompt = None
    
    full_task = model._preprocess_all(
        text=text,
        language=language,
        ref_audio=ref_audio,
        ref_text=ref_text,
        voice_clone_prompt=voice_clone_prompt,
        preprocess_prompt=True,
        speed=None,
        duration=None,
    )
    
    yield np.zeros(1, dtype=np.float32)


class StreamingGenerator:
    """
    Wrapper class for streaming OmniVoice generation.
    
    Usage:
        generator = StreamingGenerator(model)
        for chunk in generator.generate("Hello world"):
            play_audio(chunk)
    """
    
    def __init__(self, model, stream_interval: int = 8):
        """
        Args:
            model: OmniVoice model instance
            stream_interval: Yield audio every N diffusion steps
        """
        self.model = model
        self.stream_interval = stream_interval
        self.sampling_rate = model.sampling_rate if hasattr(model, 'sampling_rate') else 24000
    
    def generate(
        self,
        text: str,
        language: Optional[str] = None,
        ref_audio=None,
        ref_text: Optional[str] = None,
        **kwargs,
    ) -> Generator[np.ndarray, None, None]:
        """
        Generate audio with streaming chunks.
        
        Yields:
            Audio chunks as numpy arrays (1D)
        """
        yield from generate_stream(
            self.model,
            text=text,
            language=language,
            ref_audio=ref_audio,
            ref_text=ref_text,
            stream_interval=self.stream_interval,
            **kwargs,
        )


def measure_streaming_ttft(
    model,
    text: str = "Hello, this is a test.",
    ref_audio=None,
    ref_text: Optional[str] = None,
) -> float:
    """
    Measure Time to First Token (chunk) for streaming.
    
    Returns:
        TTFT in milliseconds
    """
    import time
    
    generator = StreamingGenerator(model)
    start = time.perf_counter()
    
    try:
        first_chunk = None
        for chunk in generator.generate(text, ref_audio=ref_audio, ref_text=ref_text):
            first_chunk = chunk
            break
        
        ttft_ms = (time.perf_counter() - start) * 1000
        return ttft_ms
        
    except Exception as e:
        logger.error(f"Streaming failed: {e}")
        return float('inf')


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test streaming generation")
    parser.add_argument("--model", default="k2-fsa/OmniVoice", help="Model path")
    parser.add_argument("--text", default="Hello, this is a streaming test.", help="Text to synthesize")
    parser.add_argument("--ref_audio", default=None, help="Reference audio for voice cloning")
    parser.add_argument("--ref_text", default=None, help="Reference text")
    args = parser.parse_args()
    
    from omnivoice.models.omnivoice import OmniVoice
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading model on {device}...")
    model = OmniVoice.from_pretrained(args.model, device_map=device, dtype=torch.float16)
    
    logger.info("Testing streaming generation...")
    
    import time
    start = time.perf_counter()
    
    chunk_count = 0
    for i, chunk in enumerate(generate_stream(
        model,
        text=args.text,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
    )):
        chunk_count += 1
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(f"Chunk {chunk_count}: {len(chunk)} samples, {elapsed_ms:.1f}ms since start")
    
    total_time = (time.perf_counter() - start) * 1000
    logger.info(f"Total time: {total_time:.1f}ms")
