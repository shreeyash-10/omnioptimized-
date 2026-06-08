"""
Streaming generation for OmniVoice.

Adds streaming capability while preserving normal generation.

Usage:
    # Normal (backward compatible)
    audio = model.generate(text="Hello")
    
    # Streaming - yields chunks
    for chunk in model.generate_stream(text="Hello"):
        play(chunk)
"""

import math
import time
from typing import Generator, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from omnivoice.models.omnivoice import (
    OmniVoice,
    OmniVoiceGenerationConfig,
    GenerationTask,
    _get_time_steps,
)


def generate_stream(
    self,
    text: str,
    language: Optional[str] = None,
    num_steps: int = 16,
    stream_every: int = 4,
    guidance_scale: float = 2.0,
    **kwargs,
) -> Generator[np.ndarray, None, None]:
    """
    Generate audio with streaming chunks.
    
    Yields audio chunks as they become available, enabling:
    - TTFT = time until first chunk (not full generation)
    - Progressive playback for user experience
    
    Args:
        text: Text to synthesize
        language: Language code
        num_steps: Total diffusion steps
        stream_every: Yield after every N steps (default 4)
        guidance_scale: CFG scale
        **kwargs: Other generation params
        
    Yields:
        Audio chunks (numpy arrays)
    """
    gen_config = OmniVoiceGenerationConfig(
        num_step=num_steps,
        guidance_scale=guidance_scale,
        preprocess_prompt=kwargs.get('preprocess_prompt', True),
        postprocess_output=False,  # Don't postprocess chunks
        denoise=kwargs.get('denoise', True),
        t_shift=kwargs.get('t_shift', 0.1),
    )
    
    task = self._preprocess_all(
        text=text,
        language=language,
        ref_text=None,
        ref_audio=None,
        voice_clone_prompt=None,
        instruct=kwargs.get('instruct'),
        preprocess_prompt=gen_config.preprocess_prompt,
        speed=None,
        duration=None,
    )
    
    B = task.batch_size
    C = self.config.num_audio_codebook
    
    inputs_list = [
        self._prepare_inference_inputs(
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
    pad_id = self.config.audio_mask_id
    
    batch_input_ids = torch.full(
        (2 * B, C, max_c_len), pad_id, dtype=torch.long, device=self.device
    )
    batch_audio_mask = torch.zeros((2 * B, max_c_len), dtype=torch.bool, device=self.device)
    batch_attention_mask = torch.zeros((2 * B, 1, max_c_len, max_c_len), dtype=torch.bool, device=self.device)
    
    for i, inp in enumerate(inputs_list):
        c_len, u_len = c_lens[i], task.target_lens[i]
        batch_input_ids[i, :, :c_len] = inp["input_ids"]
        batch_audio_mask[i, :c_len] = inp["audio_mask"]
        batch_attention_mask[i, :, :c_len, :c_len] = True
        batch_input_ids[B + i, :, :u_len] = inp["input_ids"][..., -u_len:]
        batch_audio_mask[B + i, :u_len] = inp["audio_mask"][..., -u_len:]
        batch_attention_mask[B + i, :, :u_len, :u_len] = True
        if max_c_len > u_len:
            pad_diag = torch.arange(u_len, max_c_len, device=self.device)
            batch_attention_mask[B + i, :, pad_diag, pad_diag] = True
    
    tokens = torch.full(
        (B, C, max(task.target_lens)),
        self.config.audio_mask_id,
        dtype=torch.long,
        device=self.device,
    )
    
    timesteps = _get_time_steps(
        t_start=0.0, t_end=1.0, num_step=gen_config.num_step, t_shift=gen_config.t_shift
    ).tolist()
    
    schedules = []
    for t_len in task.target_lens:
        total_mask = t_len * C
        rem = total_mask
        sched = []
        for step in range(gen_config.num_step):
            num = rem if step == gen_config.num_step - 1 else min(
                math.ceil(total_mask * (timesteps[step + 1] - timesteps[step])), rem
            )
            sched.append(int(num))
            rem -= int(num)
        schedules.append(sched)
    
    layer_ids = torch.arange(C, device=self.device).view(1, -1, 1)
    
    # Track which positions are "finalized" (unmasked)
    last_yielded_step = -1
    
    for step in range(gen_config.num_step):
        batch_logits = self(
            input_ids=batch_input_ids,
            audio_mask=batch_audio_mask,
            attention_mask=batch_attention_mask,
        ).logits.to(torch.float32)
        
        for i in range(B):
            k = schedules[i][step]
            if k <= 0:
                continue
            
            c_len, t_len = c_lens[i], task.target_lens[i]
            c_logits = batch_logits[i : i + 1, :, c_len - t_len : c_len, :]
            u_logits = batch_logits[B + i : B + i + 1, :, :t_len, :]
            
            pred_tokens, scores = self._predict_tokens_with_scoring(c_logits, u_logits, gen_config)
            scores = scores - (layer_ids * gen_config.layer_penalty_factor)
            
            if gen_config.position_temperature > 0.0:
                from omnivoice.models.omnivoice import _gumbel_sample
                scores = _gumbel_sample(scores, gen_config.position_temperature)
            
            sample_tokens = tokens[i : i + 1, :, :t_len]
            scores.masked_fill_(sample_tokens != self.config.audio_mask_id, -float("inf"))
            
            _, topk_idx = torch.topk(scores.flatten(), k)
            flat_tokens = sample_tokens.flatten()
            flat_tokens[topk_idx] = pred_tokens.flatten()[topk_idx]
            sample_tokens.copy_(flat_tokens.view_as(sample_tokens))
            
            tokens[i : i + 1, :, :t_len] = sample_tokens
            batch_input_ids[i : i + 1, :, c_len - t_len : c_len] = sample_tokens
            batch_input_ids[B + i : B + i + 1, :, :t_len] = sample_tokens
        
        # Yield chunk at intervals
        if step > 0 and (step % stream_every == 0 or step == gen_config.num_step - 1):
            if step > last_yielded_step:
                last_yielded_step = step
                
                # Decode current tokens
                current_tokens = tokens[0, :, : task.target_lens[0]]
                
                try:
                    audio_chunk = self.audio_tokenizer.decode(
                        current_tokens.unsqueeze(0)
                    ).audio_values[0].cpu().numpy()
                    
                    yield audio_chunk
                    
                except Exception as e:
                    pass


def add_streaming_to_model():
    """Add streaming method to OmniVoice class."""
    OmniVoice.generate_stream = generate_stream


# Monkey-patch the class
OmniVoice.generate_stream = generate_stream
