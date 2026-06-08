#!/usr/bin/env python3
"""
Concurrent TTS Server for LiveKit
=================================

Handles multiple concurrent TTS requests with:
- Request pooling and batching
- Async streaming responses
- Continuous batching for optimal throughput
- WebSocket support for real-time streaming

Architecture:
    LiveKit Agents --WebSocket--> [ConcurrentTTSServer] --Batch Inference--> OmniVoice
                                 [Request Pool + Batcher]
                                 [Streaming Responses]

Usage:
    # Start server
    python concurrent_tts_server.py --port 8000
    
    # Client (LiveKit Agent)
    websocket = await websockets.connect("ws://localhost:8000/tts/stream")
    await websocket.send(json.dumps({"text": "Hello world", "request_id": "123"}))
    async for message in websocket:
        data = json.loads(message)
        if data["type"] == "audio":
            # Play audio chunk
            pass
"""

import asyncio
import json
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, AsyncIterator
from enum import Enum
import base64
import io
import os

import numpy as np
import torch
from aiohttp import web, WSMsgType
import soundfile as sf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class RequestStatus(Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class TTSRequest:
    """Single TTS request."""
    request_id: str
    text: str
    language: Optional[str] = None
    num_steps: int = 8
    guidance_scale: float = 2.0
    priority: int = 0
    status: RequestStatus = RequestStatus.QUEUED
    created_at: float = field(default_factory=time.time)
    result_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    error: Optional[str] = None
    # Voice cloning
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    
    def __lt__(self, other):
        if self.priority != other.priority:
            return self.priority < other.priority
        return self.created_at < other.created_at


@dataclass
class BatchConfig:
    """Batching configuration."""
    max_batch_size: int = 8
    max_wait_ms: float = 50.0
    num_steps: int = 8
    guidance_scale: float = 2.0
    warmup_iterations: int = 5


class RequestPool:
    """
    Manages incoming TTS requests and forms batches.
    
    Collects requests over a time window and processes them together
    for optimal GPU utilization.
    """
    
    def __init__(self, config: BatchConfig):
        self.config = config
        self.pending_requests: Dict[str, TTSRequest] = {}
        self.request_queue: asyncio.Queue = asyncio.Queue()
        self._lock = asyncio.Lock()
        self._stats = {
            "total_requests": 0,
            "batched_requests": 0,
            "avg_batch_size": 0.0,
            "avg_latency_ms": 0.0,
        }
    
    async def submit(self, request: TTSRequest) -> str:
        """Submit a new TTS request."""
        async with self._lock:
            self.pending_requests[request.request_id] = request
            await self.request_queue.put(request)
            self._stats["total_requests"] += 1
        return request.request_id
    
    async def collect_batch(self) -> List[TTSRequest]:
        """
        Collect a batch of requests.
        
        Waits up to max_wait_ms for requests to arrive, or until
        max_batch_size is reached.
        """
        batch = []
        deadline = time.time() + self.config.max_wait_ms / 1000
        
        while len(batch) < self.config.max_batch_size:
            remaining_time = deadline - time.time()
            if remaining_time <= 0:
                break
            
            try:
                request = await asyncio.wait_for(
                    self.request_queue.get(),
                    timeout=remaining_time
                )
                batch.append(request)
            except asyncio.TimeoutError:
                break
        
        return batch
    
    async def get_result(self, request_id: str, timeout: float = 30.0):
        """Get result for a specific request."""
        async with self._lock:
            if request_id not in self.pending_requests:
                raise ValueError(f"Request {request_id} not found")
            request = self.pending_requests[request_id]
        
        try:
            result = await asyncio.wait_for(
                request.result_queue.get(),
                timeout=timeout
            )
            return result
        except asyncio.TimeoutError:
            raise TimeoutError(f"Request {request_id} timed out")
    
    def update_stats(self, batch_size: int, latency_ms: float):
        """Update batching statistics."""
        self._stats["batched_requests"] += batch_size
        
        if self._stats["avg_batch_size"] == 0:
            self._stats["avg_batch_size"] = batch_size
        else:
            self._stats["avg_batch_size"] = (
                0.9 * self._stats["avg_batch_size"] + 0.1 * batch_size
            )
        
        if self._stats["avg_latency_ms"] == 0:
            self._stats["avg_latency_ms"] = latency_ms
        else:
            self._stats["avg_latency_ms"] = (
                0.9 * self._stats["avg_latency_ms"] + 0.1 * latency_ms
            )
    
    def get_stats(self) -> Dict:
        """Get current statistics."""
        return {
            **self._stats,
            "pending_count": len(self.pending_requests),
        }


class BatchProcessor:
    """
    Processes batches of TTS requests using OmniVoice model.
    
    Runs in a separate thread to avoid blocking the event loop.
    """
    
    def __init__(self, model, config: BatchConfig, default_ref_audio: Optional[str] = None, default_ref_text: Optional[str] = None):
        self.model = model
        self.config = config
        self.executor = None
        self.default_ref_audio = default_ref_audio
        self.default_ref_text = default_ref_text
    
    def process_batch(self, requests: List[TTSRequest]) -> List[np.ndarray]:
        """
        Process a batch of requests.
        
        Returns list of audio arrays.
        """
        if not requests:
            return []
        
        texts = [r.text for r in requests]
        
        # Use default voice cloning if configured
        ref_audio = requests[0].ref_audio if requests[0].ref_audio else self.default_ref_audio
        ref_text = requests[0].ref_text if requests[0].ref_text else self.default_ref_text
        
        try:
            start_time = time.perf_counter()
            
            # Check if all requests use same voice reference (can batch)
            use_voice_clone = ref_audio is not None
            
            if use_voice_clone:
                # Process with voice cloning (batch with same reference)
                audios = self.model.generate(
                    text=texts,
                    ref_audio=ref_audio,
                    ref_text=ref_text,
                    num_step=self.config.num_steps,
                    guidance_scale=self.config.guidance_scale,
                )
            else:
                # Normal generation
                audios = self.model.generate(
                    text=texts,
                    num_step=self.config.num_steps,
                    guidance_scale=self.config.guidance_scale,
                )
            
            elapsed = (time.perf_counter() - start_time) * 1000
            logger.info(f"Processed batch of {len(requests)} in {elapsed:.1f}ms (voice_clone={use_voice_clone})")
            
            return audios
            
        except Exception as e:
            logger.error(f"Batch processing error: {e}")
            raise


class ConcurrentTTSServer:
    """
    Main concurrent TTS server.
    
    Features:
    - WebSocket endpoint for streaming TTS
    - HTTP endpoint for batch TTS
    - Request pooling and batching
    - Async streaming responses
    - Voice cloning support
    """
    
    def __init__(self, config: Optional[BatchConfig] = None, voice_clone_ref: Optional[str] = None):
        self.config = config or BatchConfig()
        self.model = None
        self.pool = RequestPool(self.config)
        self.processor = None
        self._running = False
        self._batch_task = None
        self.voice_clone_ref = voice_clone_ref
    
    async def load_model(self):
        """Load OmniVoice model."""
        import sys
        sys.path.insert(0, "/home/ubuntu/OmniVoice")
        from omnivoice.models.omnivoice import OmniVoice
        
        logger.info("Loading OmniVoice model...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.model = OmniVoice.from_pretrained(
            "k2-fsa/OmniVoice",
            device_map=device,
            dtype=torch.float16,
        )
        
        # Voice cloning reference
        if self.voice_clone_ref:
            ref_audio_path, ref_text = self.voice_clone_ref.split("|||")
            logger.info(f"Using voice clone reference: {ref_audio_path}")
        else:
            ref_audio_path = None
            ref_text = None
        
        self.processor = BatchProcessor(self.model, self.config, ref_audio_path, ref_text)
        
        logger.info("Warming up model...")
        for i in range(self.config.warmup_iterations):
            start = time.perf_counter()
            _ = self.model.generate(text="Warmup", num_step=self.config.num_steps)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            logger.info(f"Warmup {i+1}/{self.config.warmup_iterations}: {elapsed:.0f}ms")
        
        logger.info("Model ready")
    
    async def start(self):
        """Start the batch processing loop."""
        self._running = True
        self._batch_task = asyncio.create_task(self._batch_loop())
        logger.info("Concurrent TTS server started")
    
    async def stop(self):
        """Stop the server."""
        self._running = False
        if self._batch_task:
            self._batch_task.cancel()
            try:
                await self._batch_task
            except asyncio.CancelledError:
                pass
        logger.info("Concurrent TTS server stopped")
    
    async def _batch_loop(self):
        """Main batch processing loop."""
        loop = asyncio.get_event_loop()
        
        while self._running:
            try:
                batch = await self.pool.collect_batch()
                
                if not batch:
                    await asyncio.sleep(0.01)
                    continue
                
                for req in batch:
                    req.status = RequestStatus.PROCESSING
                
                start_time = time.perf_counter()
                
                audios = await loop.run_in_executor(
                    None,
                    self.processor.process_batch,
                    batch
                )
                
                elapsed = (time.perf_counter() - start_time) * 1000
                
                for req, audio in zip(batch, audios):
                    req.status = RequestStatus.COMPLETED
                    await req.result_queue.put({
                        "status": "completed",
                        "audio": audio,
                        "latency_ms": elapsed,
                    })
                
                self.pool.update_stats(len(batch), elapsed)
                
            except Exception as e:
                logger.error(f"Batch loop error: {e}")
                for req in batch:
                    req.status = RequestStatus.FAILED
                    req.error = str(e)
                    await req.result_queue.put({
                        "status": "error",
                        "error": str(e),
                    })
    
    async def handle_websocket(self, ws: web.WebSocketResponse):
        """Handle WebSocket connection for streaming TTS."""
        request_id = None
        
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                        
                        if data.get("type") == "synthesize":
                            request_id = str(uuid.uuid4())
                            text = data.get("text", "")
                            language = data.get("language")
                            num_steps = data.get("num_steps", self.config.num_steps)
                            guidance_scale = data.get("guidance_scale", self.config.guidance_scale)
                            priority = data.get("priority", 0)
                            
                            request = TTSRequest(
                                request_id=request_id,
                                text=text,
                                language=language,
                                num_steps=num_steps,
                                guidance_scale=guidance_scale,
                                priority=priority,
                            )
                            
                            await self.pool.submit(request)
                            
                            await ws.send_json({
                                "type": "queued",
                                "request_id": request_id,
                            })
                            
                            result = await self.pool.get_result(request_id)
                            
                            if result["status"] == "completed":
                                audio_np = result["audio"]
                                
                                buffer = io.BytesIO()
                                sf.write(buffer, audio_np, 24000, format='WAV')
                                buffer.seek(0)
                                audio_base64 = base64.b64encode(buffer.read()).decode()
                                
                                await ws.send_json({
                                    "type": "audio",
                                    "request_id": request_id,
                                    "audio_base64": audio_base64,
                                    "sample_rate": 24000,
                                    "duration_s": len(audio_np) / 24000,
                                    "latency_ms": result["latency_ms"],
                                })
                            else:
                                await ws.send_json({
                                    "type": "error",
                                    "request_id": request_id,
                                    "error": result.get("error", "Unknown error"),
                                })
                            
                            await ws.send_json({
                                "type": "done",
                                "request_id": request_id,
                            })
                        
                        elif data.get("type") == "stats":
                            await ws.send_json({
                                "type": "stats",
                                "stats": self.pool.get_stats(),
                            })
                    
                    except json.JSONDecodeError:
                        await ws.send_json({
                            "type": "error",
                            "error": "Invalid JSON",
                        })
                
                elif msg.type == WSMsgType.ERROR:
                    logger.error(f"WebSocket error: {ws.exception()}")
                    break
        
        except Exception as e:
            logger.error(f"WebSocket handler error: {e}")
        
        return ws
    
    async def handle_http_generate(self, request: web.Request):
        """Handle HTTP POST for TTS generation."""
        try:
            data = await request.json()
            
            request_id = str(uuid.uuid4())
            text = data.get("text", "")
            language = data.get("language")
            num_steps = data.get("num_steps", self.config.num_steps)
            guidance_scale = data.get("guidance_scale", self.config.guidance_scale)
            
            if not text:
                return web.json_response({"error": "text is required"}, status=400)
            
            tts_request = TTSRequest(
                request_id=request_id,
                text=text,
                language=language,
                num_steps=num_steps,
                guidance_scale=guidance_scale,
            )
            
            await self.pool.submit(tts_request)
            
            result = await self.pool.get_result(request_id, timeout=30.0)
            
            if result["status"] == "completed":
                audio_np = result["audio"]
                
                buffer = io.BytesIO()
                sf.write(buffer, audio_np, 24000, format='WAV')
                buffer.seek(0)
                audio_base64 = base64.b64encode(buffer.read()).decode()
                
                return web.json_response({
                    "request_id": request_id,
                    "status": "completed",
                    "audio_base64": audio_base64,
                    "sample_rate": 24000,
                    "duration_s": len(audio_np) / 24000,
                    "latency_ms": result["latency_ms"],
                })
            else:
                return web.json_response({
                    "request_id": request_id,
                    "status": "error",
                    "error": result.get("error", "Unknown error"),
                }, status=500)
        
        except TimeoutError:
            return web.json_response({"error": "Request timed out"}, status=504)
        except Exception as e:
            logger.error(f"HTTP handler error: {e}")
            return web.json_response({"error": str(e)}, status=500)
    
    async def handle_batch_generate(self, request: web.Request):
        """Handle HTTP POST for batch TTS generation."""
        try:
            data = await request.json()
            texts = data.get("texts", [])
            
            if not texts:
                return web.json_response({"error": "texts array is required"}, status=400)
            
            if len(texts) > self.config.max_batch_size:
                return web.json_response({
                    "error": f"Max batch size is {self.config.max_batch_size}"
                }, status=400)
            
            start_time = time.perf_counter()
            
            audios = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.model.generate(
                    text=texts,
                    num_step=self.config.num_steps,
                    guidance_scale=self.config.guidance_scale,
                )
            )
            
            elapsed = (time.perf_counter() - start_time) * 1000
            
            results = []
            for audio in audios:
                buffer = io.BytesIO()
                sf.write(buffer, audio, 24000, format='WAV')
                buffer.seek(0)
                audio_base64 = base64.b64encode(buffer.read()).decode()
                results.append({
                    "audio_base64": audio_base64,
                    "sample_rate": 24000,
                    "duration_s": len(audio) / 24000,
                })
            
            return web.json_response({
                "status": "completed",
                "total_time_ms": elapsed,
                "count": len(results),
                "results": results,
            })
        
        except Exception as e:
            logger.error(f"Batch handler error: {e}")
            return web.json_response({"error": str(e)}, status=500)
    
    async def handle_health(self, request: web.Request):
        """Health check endpoint."""
        return web.json_response({
            "status": "healthy",
            "model_loaded": self.model is not None,
            "stats": self.pool.get_stats(),
        })
    
    async def handle_stats(self, request: web.Request):
        """Get server statistics."""
        return web.json_response(self.pool.get_stats())


async def create_app(config: Optional[BatchConfig] = None, voice_clone_ref: Optional[str] = None):
    """Create and configure the web application."""
    server = ConcurrentTTSServer(config, voice_clone_ref)
    await server.load_model()
    await server.start()
    
    app = web.Application()
    app['server'] = server
    
    app.router.add_get('/health', server.handle_health)
    app.router.add_get('/stats', server.handle_stats)
    app.router.add_post('/generate', server.handle_http_generate)
    app.router.add_post('/generate/batch', server.handle_batch_generate)
    app.router.add_get('/tts/stream', server.handle_websocket)
    
    async def on_cleanup(app):
        await server.stop()
    
    app.on_cleanup.append(on_cleanup)
    
    return app


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Concurrent TTS Server")
    parser.add_argument('--port', type=int, default=8000, help='Server port')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Server host')
    parser.add_argument('--max-batch-size', type=int, default=8, help='Max batch size')
    parser.add_argument('--max-wait-ms', type=float, default=50.0, help='Max wait time in ms')
    parser.add_argument('--num-steps', type=int, default=8, help='Diffusion steps')
    parser.add_argument('--voice-clone', type=str, default=None, help='Voice clone reference: <audio_path>|||<ref_text>')
    args = parser.parse_args()
    
    config = BatchConfig(
        max_batch_size=args.max_batch_size,
        max_wait_ms=args.max_wait_ms,
        num_steps=args.num_steps,
    )
    
    async def run():
        app = await create_app(config, args.voice_clone)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, args.host, args.port)
        
        print(f"\n{'=' * 70}")
        print("CONCURRENT TTS SERVER FOR LIVEKIT")
        print(f"{'=' * 70}")
        print(f"\nEndpoints:")
        print(f"  WebSocket:  ws://{args.host}:{args.port}/tts/stream")
        print(f"  HTTP POST:  http://{args.host}:{args.port}/generate")
        print(f"  Batch POST: http://{args.host}:{args.port}/generate/batch")
        print(f"  Health:     http://{args.host}:{args.port}/health")
        print(f"  Stats:      http://{args.host}:{args.port}/stats")
        print(f"\nConfig:")
        print(f"  Batch size: {config.max_batch_size}")
        print(f"  Wait time:  {config.max_wait_ms}ms")
        print(f"  Num steps:  {config.num_steps}")
        print(f"\n{'=' * 70}")
        print("Press Ctrl+C to stop\n")
        
        await site.start()
        
        try:
            while True:
                await asyncio.sleep(3600)
        except asyncio.CancelledError:
            pass
        finally:
            await runner.cleanup()
    
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        print("\nShutting down...")


if __name__ == "__main__":
    main()
