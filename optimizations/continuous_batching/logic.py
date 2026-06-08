#!/usr/bin/env python3
"""
Continuous Batching System

Implements dynamic batching for handling concurrent TTS requests efficiently.
Target: 2-3x throughput improvement for variable request patterns.

Architecture:
    - Request queue with timeout and max batch size
    - Dynamic batch formation based on request arrival
    - Concurrent request handling with priority queue
"""

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class RequestStatus(Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class TTSRequest:
    """Single TTS generation request."""
    id: str
    text: str
    language: Optional[str] = None
    num_steps: int = 16
    guidance_scale: float = 2.0
    priority: int = 0
    status: RequestStatus = RequestStatus.QUEUED
    result: Optional[np.ndarray] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    
    def __lt__(self, other):
        """Priority queue ordering (lower is higher priority)."""
        if self.priority != other.priority:
            return self.priority < other.priority
        return self.created_at < other.created_at


@dataclass
class BatchConfig:
    """Batching configuration."""
    max_batch_size: int = 8
    max_wait_ms: float = 50.0  # Max time to wait for batch formation
    min_batch_size: int = 1  # Minimum before processing
    timeout_ms: float = 30000.0  # Request timeout


class ContinuousBatcher:
    """
    Continuous batching system for TTS inference.
    
    Features:
    - Dynamic batch formation based on request arrival
    - Priority queue with request prioritization
    - Timeout handling for request batches
    - Concurrent processing with thread pool
    """
    
    def __init__(
        self,
        model: Any,
        config: Optional[BatchConfig] = None,
    ):
        self.model = model
        self.config = config or BatchConfig()
        self.request_queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self.pending_requests: Dict[str, TTSRequest] = {}
        self.active_requests: Dict[str, TTSRequest] = {}
        self.completed_requests: Dict[str, TTSRequest] = {}
        self.executor = ThreadPoolExecutor(max_workers=4)
        self._running = False
        self._lock = asyncio.Lock()
        self._stats = {
            "total_requests": 0,
            "batched_requests": 0,
            "avg_batch_size": 0.0,
            "avg_latency_ms": 0.0,
            "throughput": 0.0,
        }
    
    async def start(self):
        """Start the batching loop."""
        self._running = True
        asyncio.create_task(self._batch_loop())
        logger.info("Continuous batching started")
    
    async def stop(self):
        """Stop the batching loop."""
        self._running = False
        self.executor.shutdown(wait=True)
        logger.info("Continuous batching stopped")
    
    async def submit(self, request: TTSRequest) -> str:
        """Submit a new TTS request."""
        async with self._lock:
            self.pending_requests[request.id] = request
            await self.request_queue.put(request)
            self._stats["total_requests"] += 1
        
        logger.debug(f"Request {request.id} submitted")
        return request.id
    
    async def get_result(self, request_id: str, timeout: float = 30.0) -> TTSRequest:
        """Wait for request completion and return result."""
        deadline = time.time() + timeout
        
        while time.time() < deadline:
            async with self._lock:
                if request_id in self.completed_requests:
                    return self.completed_requests.pop(request_id)
            
            await asyncio.sleep(0.01)
        
        raise TimeoutError(f"Request {request_id} timed out")
    
    async def _batch_loop(self):
        """Main batching loop."""
        batch: List[TTSRequest] = []
        batch_start_time = time.time()
        
        while self._running:
            try:
                # Wait for next request with timeout
                wait_timeout = max(0.001, self.config.max_wait_ms / 1000)
                
                try:
                    request = await asyncio.wait_for(
                        self.request_queue.get(),
                        timeout=wait_timeout,
                    )
                    batch.append(request)
                    batch_start_time = time.time()
                except asyncio.TimeoutError:
                    pass
                
                # Check if batch is ready
                time_waiting = (time.time() - batch_start_time) * 1000
                batch_ready = (
                    len(batch) >= self.config.max_batch_size or
                    (len(batch) > 0 and time_waiting >= self.config.max_wait_ms)
                )
                
                if batch_ready:
                    await self._process_batch(batch)
                    batch = []
                    batch_start_time = time.time()
                
            except Exception as e:
                logger.error(f"Batch loop error: {e}")
                await asyncio.sleep(0.1)
    
    async def _process_batch(self, requests: List[TTSRequest]):
        """Process a batch of requests."""
        if not requests:
            return
        
        logger.info(f"Processing batch of {len(requests)} requests")
        
        # Move to active
        async with self._lock:
            for req in requests:
                req.status = RequestStatus.PROCESSING
                req.started_at = time.time()
                self.active_requests[req.id] = req
                if req.id in self.pending_requests:
                    del self.pending_requests[req.id]
        
        # Process in thread pool
        start_time = time.perf_counter()
        
        try:
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                self.executor,
                self._generate_batch_sync,
                requests,
            )
            
            # Update results
            for req, audio in zip(requests, results):
                req.result = audio
                req.status = RequestStatus.COMPLETED
                req.completed_at = time.time()
                
                async with self._lock:
                    self.completed_requests[req.id] = req
                    if req.id in self.active_requests:
                        del self.active_requests[req.id]
            
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            
            # Update stats
            self._update_stats(len(requests), elapsed_ms)
            
            logger.info(f"Batch completed: {len(requests)} requests in {elapsed_ms:.0f}ms")
            
        except Exception as e:
            logger.error(f"Batch processing error: {e}")
            
            # Mark all as failed
            for req in requests:
                req.status = RequestStatus.FAILED
                req.error = str(e)
                req.completed_at = time.time()
                
                async with self._lock:
                    self.completed_requests[req.id] = req
                    if req.id in self.active_requests:
                        del self.active_requests[req.id]
    
    def _generate_batch_sync(self, requests: List[TTSRequest]) -> List[np.ndarray]:
        """Synchronous batch generation."""
        results = []
        
        for req in requests:
            try:
                audio = self.model.generate(
                    text=req.text,
                    language=req.language,
                    num_step=req.num_steps,
                    guidance_scale=req.guidance_scale,
                )[0]
                results.append(audio)
            except Exception as e:
                logger.error(f"Error generating request {req.id}: {e}")
                raise
        
        return results
    
    def _update_stats(self, batch_size: int, elapsed_ms: float):
        """Update batching statistics."""
        stats = self._stats
        stats["batched_requests"] += batch_size
        
        # Moving average batch size
        if stats["avg_batch_size"] == 0:
            stats["avg_batch_size"] = batch_size
        else:
            stats["avg_batch_size"] = 0.9 * stats["avg_batch_size"] + 0.1 * batch_size
        
        # Moving average latency
        avg_latency = elapsed_ms / batch_size
        if stats["avg_latency_ms"] == 0:
            stats["avg_latency_ms"] = avg_latency
        else:
            stats["avg_latency_ms"] = 0.9 * stats["avg_latency_ms"] + 0.1 * avg_latency
        
        # Throughput (requests per second)
        stats["throughput"] = batch_size / (elapsed_ms / 1000)
    
    def get_stats(self) -> Dict:
        """Get current statistics."""
        return {
            **self._stats,
            "pending_count": len(self.pending_requests),
            "active_count": len(self.active_requests),
            "completed_count": len(self.completed_requests),
        }


class BatchedAPI:
    """
    API wrapper with continuous batching.
    
    Example:
        api = BatchedAPI(model)
        await api.start()
        
        request_id = await api.submit_request("Hello world")
        result = await api.get_result(request_id)
        
        await api.stop()
    """
    
    def __init__(self, model, config: Optional[BatchConfig] = None):
        self.model = model
        self.batcher = ContinuousBatcher(model, config)
        self._request_counter = 0
    
    async def start(self):
        await self.batcher.start()
    
    async def stop(self):
        await self.batcher.stop()
    
    def _generate_id(self) -> str:
        self._request_counter += 1
        return f"req_{self._request_counter:06d}"
    
    async def synthesize(
        self,
        text: str,
        language: Optional[str] = None,
        num_steps: int = 16,
        guidance_scale: float = 2.0,
        priority: int = 0,
    ) -> TTSRequest:
        """
        Submit a TTS request and wait for completion.
        
        Args:
            text: Text to synthesize
            language: Optional language
            num_steps: Diffusion steps
            guidance_scale: Guidance scale
            priority: Request priority (0 = highest)
            
        Returns:
            TTSRequest with result
        """
        request = TTSRequest(
            id=self._generate_id(),
            text=text,
            language=language,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            priority=priority,
        )
        
        await self.batcher.submit(request)
        result = await self.batcher.get_result(request.id)
        
        return result
    
    async def synthesize_async(
        self,
        text: str,
        language: Optional[str] = None,
        num_steps: int = 16,
        guidance_scale: float = 2.0,
        priority: int = 0,
    ) -> str:
        """
        Submit a TTS request without waiting.
        
        Returns:
            Request ID
        """
        request = TTSRequest(
            id=self._generate_id(),
            text=text,
            language=language,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            priority=priority,
        )
        
        await self.batcher.submit(request)
        return request.id
    
    async def get_request(self, request_id: str) -> TTSRequest:
        """Get request by ID."""
        return await self.batcher.get_result(request_id)
    
    def get_stats(self) -> Dict:
        """Get batching statistics."""
        return self.batcher.get_stats()


async def benchmark_batching():
    """Benchmark continuous batching system."""
    import sys
    sys.path.insert(0, "/home/ubuntu/OmniVoice")
    from omnivoice.models.omnivoice import OmniVoice
    
    logger.info("Loading model...")
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda", dtype=torch.float16)
    
    # Warmup
    logger.info("Warming up...")
    for _ in range(5):
        model.generate(text="Warmup", num_step=16)
    
    # Create API
    api = BatchedAPI(model, BatchConfig(max_batch_size=8, max_wait_ms=50))
    await api.start()
    
    # Test requests
    test_texts = [
        "Hello world",
        "This is a test",
        "How are you doing today",
        "The quick brown fox jumps over the lazy dog",
        "Testing continuous batching system",
    ]
    
    logger.info("\n=== Batching Benchmark ===")
    
    # Submit concurrent requests
    start_time = time.perf_counter()
    
    tasks = []
    for i in range(20):
        text = test_texts[i % len(test_texts)]
        tasks.append(api.synthesize(text, num_steps=16))
    
    results = await asyncio.gather(*tasks)
    
    total_time = (time.perf_counter() - start_time) * 1000
    
    # Results
    stats = api.get_stats()
    logger.info(f"\nTotal time: {total_time:.0f}ms")
    logger.info(f"Requests: {len(results)}")
    logger.info(f"Avg latency: {stats['avg_latency_ms']:.0f}ms")
    logger.info(f"Throughput: {stats['throughput']:.1f} req/s")
    logger.info(f"Avg batch size: {stats['avg_batch_size']:.1f}")
    
    await api.stop()


if __name__ == "__main__":
    asyncio.run(benchmark_batching())
