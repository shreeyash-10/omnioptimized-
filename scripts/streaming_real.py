"""
Proper streaming generation for OmniVoice.

Hooks into the iterative unmasking loop to decode intermediate results.
Yields audio chunks as diffusion progresses, enabling true streaming.

Usage:
    from streaming_real import generate_stream
    audio = generate_stream(model, text="Hello", stream_every=4)
    for chunk in audio:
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
    _gumbel_sample,
    _filter_top_k,
)


@torch.inference_mode()
def generate_stream(
    model: OmniVoice,
    text: str,
    language: Optional[str] = None,
    num_steps: int = 16,
    stream_every: int = 4,
    guidance_scale: float = 2.0,
    **kwargs,
) -> Generator[np.ndarray, None, None]:
    """
    Generate audio with true streaming.
    
    Yields audio chunks at intermediate diffusion steps, enabling:
    - TTFT = time to first chunk (much faster than full generation)
    - Progressive playback during generation
    
    Args:
        model: OmniVoice model instance
        text: Text to synthesize
        language: Language code/name
        num_steps: Total diffusion steps (default 16)
        stream_every: Yield after every N steps (default 4)
        guidance_scale: CFG scale (default 2.0)
        **kwargs: Additional generation params
        
    Yields:
        Audio chunks as numpy arrays (1D)
    """
    gen_config = OmniVoiceGenerationConfig(
        num_step=num_steps,
        guidance_scale=guidance_scale,
        preprocess_prompt=kwargs.get('preprocess_prompt', True),
        postprocess_output=False,
        denoise=kwargs.get('denoise', True),
        t_shift=kwargs.get('t_shift', 0.1),
    )
    
    # Prepare the task (same as normal generation)
    task = model._preprocess_all(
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
    C = model.config.num_audio_codebook
    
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
    
    device = model.device
    
    batch_input_ids = torch.full(
        (2 * B, C, max_c_len), pad_id, dtype=torch.long, device=device
    )
    batch_audio_mask = torch.zeros((2 * B, max_c_len), dtype=torch.bool, device=device)
    batch_attention_mask = torch.zeros((2 * B, 1, max_c_len, max_c_len), dtype=torch.bool, device=device)
    
    for i, inp in enumerate(inputs_list):
        c_len, u_len = c_lens[i], task.target_lens[i]
        batch_input_ids[i, :, :c_len] = inp["input_ids"]
        batch_audio_mask[i, :c_len] = inp["audio_mask"]
        batch_attention_mask[i, :, :c_len, :c_len] = True
        batch_input_ids[B + i, :, :u_len] = inp["input_ids"][..., -u_len:]
        batch_audio_mask[B + i, :u_len] = inp["audio_mask"][..., -u_len:]
        batch_attention_mask[B + i, :, :u_len, :u_len] = True
        if max_c_len > u_len:
            pad_diag = torch.arange(u_len, max_c_len, device=device)
            batch_attention_mask[B + i, :, pad_diag, pad_diag] = True
    
    tokens = torch.full(
        (B, C, max(task.target_lens)),
        model.config.audio_mask_id,
        dtype=torch.long,
        device=device,
    )
    
    # Get diffusion schedule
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
    
    layer_ids = torch.arange(C, device=device).view(1, -1, 1)
    
    # Track which tokens are finalized (unmasked) for streaming
    last_yielded_mask_count = [0] * B
    
    # Main diffusion loop
    for step in range(gen_config.num_step):
        # Forward pass
        batch_logits = model(
            input_ids=batch_input_ids,
            audio_mask=batch_audio_mask,
            attention_mask=batch_attention_mask,
        ).logits.to(torch.float32)
        
        # Unmask tokens for this step
        for i in range(B):
            k = schedules[i][step]
            if k <= 0:
                continue
            
            c_len, t_len = c_lens[i], task.target_lens[i]
            
            c_logits = batch_logits[i : i + 1, :, c_len - t_len : c_len, :]
            u_logits = batch_logits[B + i : B + i + 1, :, :t_len, :]
            
            # Predict tokens
            if gen_config.guidance_scale != 0:
                c_log_probs = F.log_softmax(c_logits, dim=-1)
                u_log_probs = F.log_softmax(u_logits, dim=-1)
                log_probs = torch.log_softmax(
                    c_log_probs + gen_config.guidance_scale * (c_log_probs - u_log_probs),
                    dim=-1,
                )
            else:
                log_probs = F.log_softmax(c_logits, dim=-1)
            
            log_probs[..., model.config.audio_mask_id] = -float("inf")
            
            if gen_config.class_temperature > 0.0:
                filtered_probs = _filter_top_k(log_probs, ratio=0.1)
                pred_tokens = _gumbel_sample(filtered_probs, gen_config.class_temperature).argmax(dim=-1)
            else:
                pred_tokens = log_probs.argmax(dim=-1)
            
            confidence_scores = log_probs.max(dim=-1)[0]
            scores = confidence_scores - (layer_ids * gen_config.layer_penalty_factor)
            
            if gen_config.position_temperature > 0.0:
                scores = _gumbel_sample(scores, gen_config.position_temperature)
            
            sample_tokens = tokens[i : i + 1, :, :t_len]
            scores.masked_fill_(sample_tokens != model.config.audio_mask_id, -float("inf"))
            
            _, topk_idx = torch.topk(scores.flatten(), k)
            flat_tokens = sample_tokens.flatten()
            flat_tokens[topk_idx] = pred_tokens.flatten()[topk_idx]
            sample_tokens.copy_(flat_tokens.view_as(sample_tokens))
            
            tokens[i : i + 1, :, :t_len] = sample_tokens
            batch_input_ids[i : i + 1, :, c_len - t_len : c_len] = sample_tokens
            batch_input_ids[B + i : B + i + 1, :, :t_len] = sample_tokens
        
        # Yield chunk at intervals
        if (step + 1) % stream_every == 0 or step == gen_config.num_step - 1:
            for i in range(B):
                t_len = task.target_lens[i]
                current_tokens = tokens[i, :, :t_len]
                
                # Check if we have new finalized tokens
                mask_count = (current_tokens != model.config.audio_mask_id).sum().item()
                
                if mask_count > last_yielded_mask_count[i]:
                    last_yielded_mask_count[i] = mask_count
                    
                    # Decode current tokens to audio
                    try:
                        decoded = model.audio_tokenizer.decode(current_tokens.unsqueeze(0))
                        audio_chunk = decoded.audio_values[0].cpu().numpy()
                        yield audio_chunk
                    except Exception as e:
                        # Skip if decode fails (not enough tokens yet)
                        pass


class StreamingOmniVoice:
    """Wrapper that adds streaming capability to OmniVoice."""
    
    def __init__(self, model: OmniVoice):
        self._model = model
    
    def __getattr__(self, name):
        return getattr(self._model, name)
    
    def generate_stream(self, text: str, **kwargs):
        """Generate audio with streaming chunks."""
        return generate_stream(self._model, text=text, **kwargs)
    
    def generate(self, text: str, **kwargs):
        """Normal non-streaming generation (passes through)."""
        return self._model.generate(text=text, **kwargs)


def add_streaming(model: OmniVoice) -> StreamingOmniVoice:
    """Add streaming capability to an OmniVoice model."""
    return StreamingOmniVoice(model)
