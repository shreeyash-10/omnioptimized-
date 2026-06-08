#!/usr/bin/env python3
"""
OmniVoice TTS Client SDK

Easy-to-use client for streaming and non-streaming TTS.

Usage:
    from client_sdk import OmniVoiceClient
    
    client = OmniVoiceClient("http://localhost:8000")
    
    # Non-streaming
    audio, metadata = client.generate("Hello world")
    
    # Streaming
    async for chunk in client.generate_stream("Long text here..."):
        play_audio(chunk.audio)
    
    # WebSocket streaming
    await client.connect_websocket()
    async for chunk in client.stream_websocket("Hello from websocket"):
        play_audio(chunk.audio)
"""

import asyncio
import base64
import json
from dataclasses import dataclass
from typing import AsyncIterator, Dict, Optional, Tuple

import numpy as np
import soundfile as sf
import websockets
from aiohttp import ClientSession, ClientWebSocketError
import io


@dataclass
class AudioChunk:
    audio: np.ndarray
    sample_rate: int
    duration_s: float
    chunk_index: int
    elapsed_ms: float
    is_final: bool


@dataclass
class GenerationResponse:
    audio: np.ndarray
    sample_rate: int
    duration_s: float
    ttft_ms: float
    total_ms: float


class OmniVoiceClient:
    """OmniVoice TTS API Client."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")
        self.ws_url = base_url.replace("http://", "ws://").replace("https://", "wss://")
        self._session: Optional[ClientSession] = None
        self._ws: Optional[websockets.WebSocketClientProtocol] = None
    
    async def _get_session(self) -> ClientSession:
        if self._session is None or self._session.closed:
            self._session = ClientSession()
        return self._session
    
    async def close(self):
        """Close the client session."""
        if self._session and not self._session.closed:
            await self._session.close()
        if self._ws:
            await self._ws.close()
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
    
    async def health(self) -> Dict:
        """Check server health."""
        session = await self._get_session()
        async with session.get(f"{self.base_url}/health") as resp:
            return await resp.json()
    
    async def generate(
        self,
        text: str,
        language: Optional[str] = None,
        num_steps: int = 16,
        guidance_scale: float = 2.0,
    ) -> GenerationResponse:
        """
        Non-streaming generation.
        
        Returns full audio after generation completes.
        """
        session = await self._get_session()
        
        payload = {
            "text": text,
            "language": language,
            "num_steps": num_steps,
            "guidance_scale": guidance_scale,
        }
        
        async with session.post(
            f"{self.base_url}/generate",
            json=payload,
        ) as resp:
            data = await resp.json()
            
        audio = self._decode_audio(data["audio_base64"])
        
        return GenerationResponse(
            audio=audio,
            sample_rate=data["sample_rate"],
            duration_s=data["duration_s"],
            ttft_ms=data["ttft_ms"],
            total_ms=data["total_ms"],
        )
    
    async def generate_stream(
        self,
        text: str,
        language: Optional[str] = None,
        num_steps: int = 16,
        guidance_scale: float = 2.0,
    ) -> AsyncIterator[AudioChunk]:
        """
        Streaming generation over HTTP.
        
        Yields audio chunks as they're generated.
        """
        session = await self._get_session()
        
        payload = {
            "text": text,
            "language": language,
            "num_steps": num_steps,
            "guidance_scale": guidance_scale,
            "chunk_sentences": True,
        }
        
        async with session.post(
            f"{self.base_url}/generate/stream",
            json=payload,
        ) as resp:
            async for line in resp.content:
                if not line:
                    continue
                    
                data = json.loads(line)
                audio = self._decode_audio(data["audio_base64"])
                
                yield AudioChunk(
                    audio=audio,
                    sample_rate=data["sample_rate"],
                    duration_s=data["chunk_duration_s"],
                    chunk_index=data["chunk_index"],
                    elapsed_ms=data["elapsed_ms"],
                    is_final=data["is_final"],
                )
    
    async def connect_websocket(self):
        """Connect to WebSocket endpoint."""
        self._ws = await websockets.connect(f"{self.ws_url}/ws/stream")
    
    async def stream_websocket(
        self,
        text: str,
        language: Optional[str] = None,
        num_steps: int = 16,
        guidance_scale: float = 2.0,
    ) -> AsyncIterator[AudioChunk]:
        """
        WebSocket streaming.
        
        More efficient for multiple requests.
        """
        if not self._ws or self._ws.closed:
            await self.connect_websocket()
        
        request = {
            "text": text,
            "language": language,
            "num_steps": num_steps,
            "guidance_scale": guidance_scale,
        }
        
        await self._ws.send(json.dumps(request))
        
        while True:
            try:
                data = await self._ws.recv()
                parsed = json.loads(data)
                
                if "error" in parsed:
                    raise Exception(parsed["error"])
                
                audio = self._decode_audio(parsed["audio_base64"])
                
                yield AudioChunk(
                    audio=audio,
                    sample_rate=parsed["sample_rate"],
                    duration_s=parsed["chunk_duration_s"],
                    chunk_index=parsed["chunk_index"],
                    elapsed_ms=parsed["elapsed_ms"],
                    is_final=parsed["is_final"],
                )
                
                if parsed["is_final"]:
                    break
                    
            except websockets.exceptions.ConnectionClosed:
                break
    
    def _decode_audio(self, base64_data: str) -> np.ndarray:
        """Decode base64 audio to numpy array."""
        audio_bytes = base64.b64decode(base64_data)
        buffer = io.BytesIO(audio_bytes)
        audio, _ = sf.read(buffer, dtype="float32")
        return audio


async def example_non_streaming():
    """Example: Non-streaming generation."""
    client = OmniVoiceClient("http://localhost:8000")
    
    response = await client.generate(
        text="Hello, this is a test of OmniVoice TTS.",
        language="hindi",
        num_steps=16,
    )
    
    print(f"Generated {response.duration_s:.2f}s audio in {response.total_ms:.0f}ms")
    print(f"TTFT: {response.ttft_ms:.0f}ms")
    
    import sounddevice as sd
    sd.play(response.audio, response.sample_rate)
    sd.wait()
    
    await client.close()


async def example_streaming_http():
    """Example: HTTP streaming."""
    client = OmniVoiceClient("http://localhost:8000")
    
    text = """
    This is a longer text that will be streamed in chunks.
    The user will hear the first chunk much sooner than waiting for the entire audio.
    This improves perceived latency in interactive applications.
    """
    
    print("Streaming via HTTP...")
    
    import sounddevice as sd
    
    async for chunk in client.generate_stream(text.strip(), language="hindi"):
        print(f"Chunk {chunk.chunk_index}: {chunk.elapsed_ms:.0f}ms, {chunk.duration_s:.2f}s")
        sd.play(chunk.audio, chunk.sample_rate)
        sd.wait()
    
    await client.close()


async def example_streaming_websocket():
    """Example: WebSocket streaming."""
    client = OmniVoiceClient("http://localhost:8000")
    
    texts = [
        "First sentence to synthesize.",
        "Second sentence goes here.",
        "Third and final sentence.",
    ]
    
    print("Streaming via WebSocket...")
    
    await client.connect_websocket()
    
    import sounddevice as sd
    
    for text in texts:
        print(f"\nGenerating: {text}")
        
        async for chunk in client.stream_websocket(text, language="hindi"):
            print(f"  Chunk {chunk.chunk_index}: {chunk.elapsed_ms:.0f}ms")
            sd.play(chunk.audio, chunk.sample_rate)
            sd.wait()
    
    await client.close()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python client_sdk.py [non-streaming|streaming-http|streaming-ws]")
        sys.exit(1)
    
    mode = sys.argv[1]
    
    if mode == "non-streaming":
        asyncio.run(example_non_streaming())
    elif mode == "streaming-http":
        asyncio.run(example_streaming_http())
    elif mode == "streaming-ws":
        asyncio.run(example_streaming_websocket())
    else:
        print(f"Unknown mode: {mode}")
        sys.exit(1)
