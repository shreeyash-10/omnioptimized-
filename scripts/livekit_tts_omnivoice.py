#!/usr/bin/env python3
"""
LiveKit TTS Plugin for OmniVoice

This integrates OmniVoice with LiveKit's TTS framework for real-time
audio streaming in voice AI applications.

Usage in LiveKit Agent:
    from livekit_tts_omnivoice import OmniVoiceTTS
    
    async def agent_task(ctx: JobContext):
        # Use TTS in your agent
        tts = OmniVoiceTTS()
        await ctx.room.connect()
        
        participant = await ctx.wait_for_participant()
        stream = tts.synthesize(text="Hello from OmniVoice!")
        
        async for frame in stream:
            await ctx.room.local_participant.publish_audio(frame)
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import AsyncIterator, Optional

import numpy as np
import torch
from livekit import rtc
from livekit.agents import tts, utils

logger = logging.getLogger(__name__)


@dataclass
class OmniVoiceTTSOptions:
    model_name: str = "k2-fsa/OmniVoice"
    language: Optional[str] = None
    num_steps: int = 16
    guidance_scale: float = 2.0
    sample_rate: int = 24000
    warmup_on_init: bool = True


class OmniVoiceTTS(tts.TTS):
    """
    LiveKit TTS implementation for OmniVoice.
    
    Integrates with LiveKit Agents framework for streaming audio
    synthesis in real-time voice applications.
    """
    
    def __init__(
        self,
        opts: Optional[OmniVoiceTTSOptions] = None,
        *,
        api_url: Optional[str] = None,
    ):
        """
        Initialize OmniVoice TTS.
        
        Args:
            opts: TTS options. If None, uses defaults.
            api_url: Optional URL to remote API server. If None, loads model locally.
        """
        super().__init__(
            sample_rate=opts.sample_rate if opts else 24000,
            num_channels=1,
        )
        
        self.opts = opts or OmniVoiceTTSOptions()
        self.api_url = api_url
        self._model = None
        self._device = None
        
        if api_url is None:
            # Load model locally
            self._load_model()
        else:
            # Use remote API
            logger.info(f"Using remote API: {api_url}")
    
    def _load_model(self):
        """Load OmniVoice model locally."""
        from omnivoice.models.omnivoice import OmniVoice
        
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading OmniVoice on {self._device}...")
        
        self._model = OmniVoice.from_pretrained(
            self.opts.model_name,
            device_map=self._device,
            dtype=torch.float16,
        )
        
        if self.opts.warmup_on_init:
            self._warmup()
    
    def _warmup(self, iterations: int = 5):
        """Warmup model for optimal performance."""
        logger.info(f"Warming up model ({iterations} iterations)...")
        
        for i in range(iterations):
            start = time.perf_counter()
            _ = self._model.generate(text="Warmup", num_step=self.opts.num_steps)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            logger.info(f"Warmup {i+1}/{iterations}: {elapsed:.0f}ms")
        
        logger.info("Warmup complete")
    
    def synthesize(
        self,
        text: str,
        language: Optional[str] = None,
    ) -> "OmniVoiceStream":
        """
        Synthesize text to audio.
        
        Args:
            text: Text to synthesize.
            language: Optional language override.
            
        Returns:
            Stream of audio frames.
        """
        stream = OmniVoiceStream(
            tts=self,
            text=text,
            language=language or self.opts.language,
            num_steps=self.opts.num_steps,
            guidance_scale=self.opts.guidance_scale,
            sample_rate=self.opts.sample_rate,
        )
        
        return stream


class OmniVoiceStream(tts.SynthesizedStream):
    """
    Audio stream for OmniVoice synthesis.
    
    Yields audio frames as they're generated for real-time playback.
    """
    
    def __init__(
        self,
        tts: OmniVoiceTTS,
        text: str,
        language: Optional[str],
        num_steps: int,
        guidance_scale: float,
        sample_rate: int,
    ):
        super().__init__()
        
        self._tts = tts
        self._text = text
        self._language = language
        self._num_steps = num_steps
        self._guidance_scale = guidance_scale
        self._sample_rate = sample_rate
        self._task = asyncio.create_task(self._synthesize())
    
    async def _synthesize(self):
        """Run synthesis in background."""
        try:
            if self._tts.api_url:
                await self._synthesize_remote()
            else:
                await self._synthesize_local()
        except Exception as e:
            logger.error(f"Synthesis error: {e}")
            raise
    
    async def _synthesize_local(self):
        """Local synthesis with streaming."""
        import re
        from concurrent.futures import ThreadPoolExecutor
        
        # Split text into chunks for streaming
        sentences = re.split(r'([。！？.!?])', self._text)
        
        chunks_text = []
        current = ""
        for i, part in enumerate(sentences):
            current += part
            if i % 2 == 1:
                chunks_text.append(current.strip())
                current = ""
        if current.strip():
            chunks_text.append(current.strip())
        
        if not chunks_text:
            chunks_text = [self._text]
        
        # Group into ~100 char chunks
        grouped = []
        current_group = []
        current_len = 0
        
        for sent in chunks_text:
            if current_len + len(sent) > 100 and current_group:
                grouped.append(" ".join(current_group))
                current_group = [sent]
                current_len = len(sent)
            else:
                current_group.append(sent)
                current_len += len(sent)
        
        if current_group:
            grouped.append(" ".join(current_group))
        
        # Generate each chunk in thread pool (to avoid blocking)
        loop = asyncio.get_event_loop()
        
        for chunk_text in grouped:
            def generate():
                return self._tts._model.generate(
                    text=chunk_text,
                    language=self._language,
                    num_step=self._num_steps,
                    guidance_scale=self._guidance_scale,
                )[0]
            
            # Run in thread pool
            audio = await loop.run_in_executor(None, generate)
            
            if isinstance(audio, np.ndarray):
                audio_np = audio
            else:
                audio_np = audio.cpu().numpy()
            
            # Convert to float32 if needed
            if audio_np.dtype != np.float32:
                audio_np = audio_np.astype(np.float32)
            
            # Push audio frame
            frame = rtc.AudioFrame(
                data=audio_np.tobytes(),
                sample_rate=self._sample_rate,
                num_channels=1,
                samples_per_channel=len(audio_np),
            )
            
            self._event_ch.send_nowait(tts.SynthesisEvent(
                type=tts.SynthesisEventType.AUDIO_RECEIVED,
                audio=[frame],
            ))
        
        # Send finished event
        self._event_ch.send_nowait(tts.SynthesisEvent(
            type=tts.SynthesisEventType.FINISHED,
        ))
    
    async def _synthesize_remote(self):
        """Remote synthesis via API."""
        import aiohttp
        
        async with aiohttp.ClientSession() as session:
            payload = {
                "text": self._text,
                "language": self._language,
                "num_steps": self._num_steps,
                "guidance_scale": self._guidance_scale,
            }
            
            async with session.post(
                f"{self._tts.api_url}/generate/stream",
                json=payload,
            ) as resp:
                async for line in resp.content:
                    if not line:
                        continue
                    
                    import json
                    data = json.loads(line)
                    
                    # Decode base64 audio
                    import base64
                    import io
                    import soundfile as sf
                    
                    audio_bytes = base64.b64decode(data["audio_base64"])
                    buffer = io.BytesIO(audio_bytes)
                    audio_np, _ = sf.read(buffer, dtype="float32")
                    
                    frame = rtc.AudioFrame(
                        data=audio_np.tobytes(),
                        sample_rate=self._sample_rate,
                        num_channels=1,
                        samples_per_channel=len(audio_np),
                    )
                    
                    self._event_ch.send_nowait(tts.SynthesisEvent(
                        type=tts.SynthesisEventType.AUDIO_RECEIVED,
                        audio=[frame],
                    ))
                
                self._event_ch.send_nowait(tts.SynthesisEvent(
                    type=tts.SynthesisEventType.FINISHED,
                ))
    
    async def aclose(self):
        """Close the stream."""
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass


# Example LiveKit Agent integration
async def example_agent():
    """Example: Using OmniVoice in a LiveKit Agent."""
    from livekit.agents import Agent, AgentSession
    
    # Create TTS
    tts = OmniVoiceTTS()
    
    # Or use remote API
    # tts = OmniVoiceTTS(api_url="http://localhost:8000")
    
    # Stream synthesis
    stream = tts.synthesize("Hello! Welcome to LiveKit.")
    
    async for event in stream:
        if event.type == tts.SynthesisEventType.AUDIO_RECEIVED:
            for frame in event.audio:
                # Send to LiveKit room
                # await room.local_participant.publish_audio(frame)
                logger.info(f"Received audio frame: {frame.samples_per_channel} samples")


# Example with custom configuration
def create_tts():
    """Create TTS with custom options."""
    opts = OmniVoiceTTSOptions(
        model_name="k2-fsa/OmniVoice",
        language="hindi",
        num_steps=8,  # Faster generation
        guidance_scale=2.0,
        warmup_on_init=True,
    )
    
    tts = OmniVoiceTTS(opts=opts)
    
    return tts


# Example: Connect to remote server
def create_tts_remote():
    """Create TTS with remote API server."""
    tts = OmniVoiceTTS(
        api_url="http://your-server:8000"
    )
    return tts


if __name__ == "__main__":
    # Test the TTS locally
    import sounddevice as sd
    
    async def test():
        tts = OmniVoiceTTS()
        
        print("Synthesizing...")
        stream = tts.synthesize("Hello, this is a test of OmniVoice!")
        
        audio_chunks = []
        
        async for event in stream:
            if event.type == tts.SynthesisEventType.AUDIO_RECEIVED:
                for frame in event.audio:
                    # Convert bytes to numpy
                    audio = np.frombuffer(frame.data, dtype=np.float32)
                    audio_chunks.append(audio)
                    print(f"Received chunk: {len(audio)} samples")
        
        print(f"Total chunks: {len(audio_chunks)}")
        
        if audio_chunks:
            full_audio = np.concatenate(audio_chunks)
            print(f"Total duration: {len(full_audio) / 24000:.2f}s")
            
            sd.play(full_audio, 24000)
            sd.wait()
    
    asyncio.run(test())
