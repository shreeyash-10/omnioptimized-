#!/usr/bin/env python3
"""
LiveKit TTS Client - Connects to Concurrent TTS Server

Usage:
    python livekit_tts_client.py --server ws://localhost:8000/tts/stream
    
Example in LiveKit Agent:
    from livekit_tts_client import ConcurrentTTSClient
    
    tts = ConcurrentTTSClient("ws://localhost:8000/tts/stream")
    audio = await tts.synthesize("Hello world")
"""

import asyncio
import json
import logging
import base64
import io
from typing import Optional
import soundfile as sf
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class ConcurrentTTSClient:
    """
    Client for Concurrent TTS Server.
    
    Supports both WebSocket streaming and HTTP requests.
    """
    
    def __init__(self, server_url: str = "ws://localhost:8000"):
        self.server_url = server_url
        self.websocket_url = f"{server_url}/tts/stream"
        self.http_url = server_url.replace("ws://", "http://").replace("wss://", "https://")
    
    async def synthesize(
        self,
        text: str,
        language: Optional[str] = None,
        num_steps: int = 8,
        guidance_scale: float = 2.0,
        priority: int = 0,
    ) -> np.ndarray:
        """
        Synthesize text via WebSocket.
        
        Returns:
            Audio as numpy array
        """
        import websockets
        
        async with websockets.connect(self.websocket_url) as ws:
            await ws.send(json.dumps({
                "type": "synthesize",
                "text": text,
                "language": language,
                "num_steps": num_steps,
                "guidance_scale": guidance_scale,
                "priority": priority,
            }))
            
            audio_data = None
            
            while True:
                message = await ws.recv()
                data = json.loads(message)
                
                if data["type"] == "queued":
                    logger.info(f"Request queued: {data['request_id']}")
                
                elif data["type"] == "audio":
                    audio_base64 = data["audio_base64"]
                    audio_bytes = base64.b64decode(audio_base64)
                    buffer = io.BytesIO(audio_bytes)
                    audio_data, _ = sf.read(buffer)
                    logger.info(f"Received audio: {data['duration_s']:.2f}s in {data['latency_ms']:.1f}ms")
                
                elif data["type"] == "done":
                    break
                
                elif data["type"] == "error":
                    raise Exception(f"TTS error: {data['error']}")
            
            return audio_data
    
    async def synthesize_http(
        self,
        text: str,
        language: Optional[str] = None,
        num_steps: int = 8,
        guidance_scale: float = 2.0,
    ) -> np.ndarray:
        """
        Synthesize text via HTTP POST.
        
        Returns:
            Audio as numpy array
        """
        import aiohttp
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.http_url}/generate",
                json={
                    "text": text,
                    "language": language,
                    "num_steps": num_steps,
                    "guidance_scale": guidance_scale,
                }
            ) as resp:
                data = await resp.json()
                
                if data.get("status") == "completed":
                    audio_base64 = data["audio_base64"]
                    audio_bytes = base64.b64decode(audio_base64)
                    buffer = io.BytesIO(audio_bytes)
                    audio_data, _ = sf.read(buffer)
                    
                    logger.info(f"Received audio: {data['duration_s']:.2f}s in {data['latency_ms']:.1f}ms")
                    return audio_data
                else:
                    raise Exception(f"TTS error: {data.get('error', 'Unknown')}")
    
    async def batch_synthesize(self, texts: list) -> list:
        """
        Batch synthesize multiple texts via HTTP.
        
        Returns:
            List of audio arrays
        """
        import aiohttp
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.http_url}/generate/batch",
                json={"texts": texts}
            ) as resp:
                data = await resp.json()
                
                if data.get("status") == "completed":
                    audios = []
                    for result in data["results"]:
                        audio_base64 = result["audio_base64"]
                        audio_bytes = base64.b64decode(audio_base64)
                        buffer = io.BytesIO(audio_bytes)
                        audio_data, _ = sf.read(buffer)
                        audios.append(audio_data)
                    
                    logger.info(f"Batch complete: {len(audios)} samples in {data['total_time_ms']:.1f}ms")
                    return audios
                else:
                    raise Exception(f"TTS error: {data.get('error', 'Unknown')}")


async def test_concurrent_requests(client: ConcurrentTTSClient, num_requests: int = 8):
    """Test concurrent requests."""
    import time
    
    texts = [
        "Hello दोस्तों, आज बहुत अच्छा दिन है।",
        "Technology ने हमारी life बदल दी।",
        "This is a streaming TTS test.",
        "Concurrent requests are working great.",
        "Testing batch inference performance.",
        "Multiple languages supported here.",
        "WebSocket streaming is fast.",
        "LiveKit integration successful.",
    ][:num_requests]
    
    print(f"\n{'=' * 70}")
    print(f"TESTING {num_requests} CONCURRENT REQUESTS")
    print(f"{'=' * 70}\n")
    
    start_time = time.perf_counter()
    
    tasks = [
        client.synthesize(text, num_steps=8)
        for text in texts
    ]
    
    results = await asyncio.gather(*tasks)
    
    elapsed = (time.perf_counter() - start_time) * 1000
    
    print(f"\n{'=' * 70}")
    print(f"RESULTS")
    print(f"{'=' * 70}")
    print(f"Total time: {elapsed:.1f}ms")
    print(f"Requests: {len(results)}")
    for i, audio in enumerate(results):
        if audio is not None:
            print(f"  {i+1}: {len(audio)/24000:.2f}s audio")
    print(f"Avg per request: {elapsed/len(results):.1f}ms")
    print(f"{'=' * 70}\n")


async def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Concurrent TTS Client")
    parser.add_argument('--server', type=str, default='ws://localhost:8000', help='Server URL')
    parser.add_argument('--test', type=str, default='single', choices=['single', 'batch', 'concurrent'], help='Test mode')
    args = parser.parse_args()
    
    client = ConcurrentTTSClient(args.server)
    
    if args.test == 'single':
        print("\nTesting single request...")
        audio = await client.synthesize("Hello, this is a test of the concurrent TTS system.")
        if audio is not None:
            print(f"Received: {len(audio)/24000:.2f}s")
    
    elif args.test == 'batch':
        print("\nTesting batch request...")
        texts = ["Hello", "World", "Testing", "Batch"]
        audios = await client.batch_synthesize(texts)
        for i, audio in enumerate(audios):
            print(f"  {i+1}: {len(audio)/24000:.2f}s")
    
    elif args.test == 'concurrent':
        await test_concurrent_requests(client, num_requests=8)


if __name__ == "__main__":
    asyncio.run(main())
