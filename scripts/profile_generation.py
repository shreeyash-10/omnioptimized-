#!/usr/bin/env python3
"""
Detailed profiling of OmniVoice generation pipeline.

Identifies where time is spent:
1. Text tokenization
2. Audio tokenization (reference)
3. Model forward passes (per diffusion step)
4. Audio decoding (vocoder)
5. Post-processing
"""

import argparse
import json
import logging
import time
from dataclasses import dataclass

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class TimingBreakdown:
    total_ms: float
    preprocessing_ms: float
    forward_per_step_ms: list
    decode_ms: float
    postprocess_ms: float
    num_steps: int
    audio_duration_s: float
    
    def summary(self):
        total_forward = sum(self.forward_per_step_ms)
        return {
            "total_ms": round(self.total_ms, 1),
            "preprocessing_ms": round(self.preprocessing_ms, 1),
            "forward_total_ms": round(total_forward, 1),
            "forward_per_step_ms": round(np.mean(self.forward_per_step_ms), 1),
            "decode_ms": round(self.decode_ms, 1),
            "postprocess_ms": round(self.postprocess_ms, 1),
            "num_steps": self.num_steps,
            "audio_duration_s": round(self.audio_duration_s, 2),
            "rtf": round(self.total_ms / 1000 / self.audio_duration_s, 4),
            "forward_pct": round(100 * total_forward / self.total_ms, 1),
            "decode_pct": round(100 * self.decode_ms / self.total_ms, 1),
        }


def profile_generation(model, text: str, num_runs: int = 3) -> TimingBreakdown:
    """
    Profile a single generation with detailed timing.
    """
    timings = []
    
    for run in range(num_runs):
        logger.info(f"Run {run+1}/{num_runs}")
        
        start_total = time.perf_counter()
        
        model.eval()
        
        gen_config = model.OmniVoiceGenerationConfig(num_step=32, guidance_scale=2.0)
        
        start_preprocess = time.perf_counter()
        full_task = model._preprocess_all(
            text=text,
            language=None,
            ref_text=None,
            ref_audio=None,
            voice_clone_prompt=None,
            instruct=None,
            preprocess_prompt=True,
            speed=None,
            duration=None,
        )
        preprocess_time = (time.perf_counter() - start_preprocess) * 1000
        
        short_idx, long_idx = full_task.get_indices(
            gen_config, model.audio_tokenizer.config.frame_rate
        )
        
        forward_times = []
        
        if short_idx:
            short_task = full_task.slice_task(short_idx)
            
            step_times = profile_iterative_generation(model, short_task, gen_config)
            forward_times = step_times
            
        result_tokens = model._generate_iterative(short_task, gen_config)
        
        start_decode = time.perf_counter()
        audio = model._decode_and_post_process(
            result_tokens[0],
            full_task.ref_rms[0],
            gen_config
        )
        decode_time = (time.perf_counter() - start_decode) * 1000
        
        total_time = (time.perf_counter() - start_total) * 1000
        audio_duration = len(audio) / model.sampling_rate
        
        timings.append(TimingBreakdown(
            total_ms=total_time,
            preprocessing_ms=preprocess_time,
            forward_per_step_ms=forward_times,
            decode_ms=decode_time,
            postprocess_ms=0,
            num_steps=gen_config.num_step,
            audio_duration_s=audio_duration,
        ))
    
    avg_timing = TimingBreakdown(
        total_ms=np.mean([t.total_ms for t in timings]),
        preprocessing_ms=np.mean([t.preprocessing_ms for t in timings]),
        forward_per_step_ms=[np.mean([t.forward_per_step_ms[i] for t in timings if i < len(t.forward_per_step_ms)]) for i in range(min(len(t.forward_per_step_ms) for t in timings))],
        decode_ms=np.mean([t.decode_ms for t in timings]),
        postprocess_ms=0,
        num_steps=timings[0].num_steps,
        audio_duration_s=np.mean([t.audio_duration_s for t in timings]),
    )
    
    return avg_timing


def profile_iterative_generation(model, task, gen_config):
    """Profile each step of the iterative generation."""
    import math
    from omnivoice.models.omnivoice import GenerationTask, _get_time_steps
    
    B = task.batch_size
    
    inputs_list = [
        model._prepare_inference_inputs(
            task.texts[i],
            task.target_lens[i],
            task.ref_texts[i],
            task.ref_audio_tokens[i],
            task.langs[i],
            task.instructs[i],
            gen_config.denoise,
        )
        for i in range(B)
    ]
    
    c_lens = [inp["input_ids"].size(2) for inp in inputs_list]
    max_c_len = max(c_lens)
    pad_id = model.config.audio_mask_id
    
    batch_input_ids = torch.full(
        (2 * B, model.config.num_audio_codebook, max_c_len),
        pad_id,
        dtype=torch.long,
        device=model.device,
    )
    batch_audio_mask = torch.zeros(
        (2 * B, max_c_len), dtype=torch.bool, device=model.device
    )
    batch_attention_mask = torch.zeros(
        (2 * B, 1, max_c_len, max_c_len), dtype=torch.bool, device=model.device
    )
    
    for i, inp in enumerate(inputs_list):
        c_len, u_len = c_lens[i], task.target_lens[i]
        batch_input_ids[i, :, :c_len] = inp["input_ids"]
        batch_audio_mask[i, :c_len] = inp["audio_mask"]
        batch_attention_mask[i, :, :c_len, :c_len] = True
        batch_input_ids[B + i, :, :u_len] = inp["input_ids"][..., -u_len:]
        batch_audio_mask[B + i, :u_len] = inp["audio_mask"][..., -u_len:]
        batch_attention_mask[B + i, :, :u_len, :u_len] = True
        
        if max_c_len > u_len:
            pad_diag = torch.arange(u_len, max_c_len, device=model.device)
            batch_attention_mask[B + i, :, pad_diag, pad_diag] = True
    
    step_times = []
    
    for step in range(gen_config.num_step):
        step_start = time.perf_counter()
        
        batch_logits = model(
            input_ids=batch_input_ids,
            audio_mask=batch_audio_mask,
            attention_mask=batch_attention_mask,
        ).logits.to(torch.float32)
        
        step_time = (time.perf_counter() - step_start) * 1000
        step_times.append(step_time)
        
        if (step + 1) % 8 == 0:
            logger.info(f"  Step {step+1}/{gen_config.num_step}: {step_time:.1f}ms")
    
    return step_times


def profile_vocoder_decode(model, num_runs: int = 5):
    """Profile just the audio tokenizer decode step."""
    logger.info("Profiling vocoder decode...")
    
    C = model.config.num_audio_codebook
    T = 500
    
    dummy_tokens = torch.randint(0, 1025, (C, T), device=model.device)
    
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        audio = model.audio_tokenizer.decode(dummy_tokens.unsqueeze(0))
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)
    
    return {
        "avg_decode_ms": round(np.mean(times), 2),
        "tokens": T,
        "audio_samples": T * 320,
    }


def main():
    parser = argparse.ArgumentParser(description="Profile OmniVoice Generation")
    parser.add_argument("--model", default="k2-fsa/OmniVoice", help="Model path")
    parser.add_argument("--text", default="Hello, this is a profiling test.", help="Text")
    parser.add_argument("--num_runs", type=int, default=3, help="Number of runs")
    args = parser.parse_args()
    
    from omnivoice.models.omnivoice import OmniVoice
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading model on {device}...")
    
    model = OmniVoice.from_pretrained(args.model, device_map=device, dtype=torch.float16)
    
    timing = profile_generation(model, args.text, num_runs=args.num_runs)
    
    logger.info("=" * 60)
    logger.info("GENERATION TIMING BREAKDOWN")
    logger.info("=" * 60)
    for k, v in timing.summary().items():
        logger.info(f"  {k}: {v}")
    logger.info("=" * 60)
    
    vocoder_stats = profile_vocoder_decode(model)
    logger.info("VOCODER DECODE STATS")
    logger.info(f"  {vocoder_stats}")
    
    print("\n--- JSON OUTPUT ---")
    print(json.dumps({
        "generation": timing.summary(),
        "vocoder": vocoder_stats,
    }, indent=2))


if __name__ == "__main__":
    main()
