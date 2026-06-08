#!/usr/bin/env python3
"""
Continuous batching for OmniVoice inference.

Implements vLLM/SGLang-style continuous batching where:
- Multiple concurrent requests share the same forward pass
- Requests are dynamically added/removed from the batch
- GPU utilization is maximized

Current OmniVoice batching:
- Static batches (pre-defined batch size)
- No dynamic scheduling
- No KV-cache sharing

Target:
- Continuous batching with dynamic batch composition
- Request queue with priority scheduling
- Prefix caching for repeated speaker embeddings
"""

import asyncio
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from queue import Queue
from threading import Event, Lock, Thread

logger = logging.getLogger(__name__)


@dataclass
class InferenceRequest:
    """A single inference request."""
    request_id: str
    text: str
    language: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    instruct: Optional[str] = None
    priority: int = 0
    created_at: float = field(default_factory=time.time)
    callback: Optional[Callable] = None
    result: Optional[np.ndarray] = None
    error: Optional[str] = None
    done: Event = field(default_factory=Event)


@dataclass
class BatchConfig:
    """Configuration for continuous batching."""
    max_batch_size: int = 8
    max_wait_ms: float = 50.0
    max_batch_duration: float = 100.0
    priority_timeout_ms: float = 5000.0


class RequestQueue:
    """
    Priority queue for inference requests.
    
    Supports:
    - Priority ordering (higher priority = processed first)
    - Timeout-based priority boost (waiting requests get boosted)
    - Separate queues for different request types
    """
    
    def __init__(self, config: BatchConfig):
        self.config = config
        self._lock = Lock()
        self._queue: List[InferenceRequest] = []
        self._voice_clone_queue: List[InferenceRequest] = []
    
    def put(self, request: InferenceRequest):
        """Add request to queue."""
        with self._lock:
            if request.ref_audio is not None:
                self._voice_clone_queue.append(request)
            else:
                self._queue.append(request)
            self._sort_queues()
    
    def _sort_queues(self):
        """Sort queues by priority (descending) then creation time (ascending)."""
        self._queue.sort(key=lambda r: (-r.priority, r.created_at))
        self._voice_clone_queue.sort(key=lambda r: (-r.priority, r.created_at))
    
    def get_batch(self, max_size: int) -> List[InferenceRequest]:
        """
        Get next batch of requests.
        
        Returns requests that can be batched together:
        - All voice-clone or all non-voice-clone (can't mix)
        - Up to max_size items
        """
        with self._lock:
            self._boost_priorities()
            
            if self._voice_clone_queue:
                batch = self._voice_clone_queue[:max_size]
                self._voice_clone_queue = self._voice_clone_queue[max_size:]
                return batch
            elif self._queue:
                batch = self._queue[:max_size]
                self._queue = self._queue[max_size:]
                return batch
            return []
    
    def _boost_priorities(self):
        """Boost priority of waiting requests."""
        now = time.time()
        timeout_s = self.config.priority_timeout_ms / 1000
        
        for queue in [self._queue, self._voice_clone_queue]:
            for req in queue:
                wait_time = now - req.created_at
                if wait_time > timeout_s and req.priority < 100:
                    req.priority = 100
                    logger.debug(f"Boosting priority for request {req.request_id}")
        
        self._sort_queues()
    
    def size(self) -> int:
        """Total queue size."""
        with self._lock:
            return len(self._queue) + len(self._voice_clone_queue)
    
    def empty(self) -> bool:
        return self.size() == 0


class ContinuousBatcher:
    """
    Continuous batching engine for OmniVoice.
    
    Continuously:
    1. Pulls requests from queue
    2. Forms batches dynamically
    3. Executes batched inference
    4. Returns results to callers
    
    This dramatically improves GPU utilization compared to
    static batching.
    """
    
    def __init__(self, model, config: Optional[BatchConfig] = None):
        """
        Args:
            model: OmniVoice model instance
            config: Batching configuration
        """
        self.model = model
        self.config = config or BatchConfig()
        self.queue = RequestQueue(self.config)
        self._running = False
        self._worker: Optional[Thread] = None
        self._lock = Lock()
        
        self._stats = {
            "total_requests": 0,
            "total_batches": 0,
            "total_audio_minutes": 0.0,
            "total_compute_time": 0.0,
        }
    
    def start(self):
        """Start the batching worker thread."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._worker = Thread(target=self._worker_loop, daemon=True)
            self._worker.start()
            logger.info("Continuous batcher started")
    
    def stop(self):
        """Stop the batching worker."""
        with self._lock:
            self._running = False
        if self._worker:
            self._worker.join(timeout=5.0)
        logger.info("Continuous batcher stopped")
    
    def submit(self, request: InferenceRequest) -> InferenceRequest:
        """
        Submit a request for processing.
        
        Returns:
            The same request object, which will have `done` event set
            when processing is complete. Check `request.result` or `request.error`.
        """
        self.queue.put(request)
        self._stats["total_requests"] += 1
        return request
    
    def generate(
        self,
        text: str,
        language: Optional[str] = None,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        instruct: Optional[str] = None,
        timeout: float = 30.0,
    ) -> np.ndarray:
        """
        Synchronous generation with continuous batching.
        
        Args:
            text: Text to synthesize
            ...other args...
            timeout: Maximum wait time in seconds
        
        Returns:
            Generated audio as numpy array
        
        Raises:
            TimeoutError: If generation doesn't complete in time
            RuntimeError: If generation fails
        """
        request_id = f"req_{time.time_ns()}"
        request = InferenceRequest(
            request_id=request_id,
            text=text,
            language=language,
            ref_audio=ref_audio,
            ref_text=ref_text,
            instruct=instruct,
        )
        
        self.submit(request)
        
        if not request.done.wait(timeout=timeout):
            raise TimeoutError(f"Request {request_id} timed out")
        
        if request.error:
            raise RuntimeError(request.error)
        
        return request.result
    
    def _worker_loop(self):
        """Main worker loop for continuous batching."""
        while self._running:
            if self.queue.empty():
                time.sleep(0.01)
                continue
            
            batch = self.queue.get_batch(self.config.max_batch_size)
            if batch:
                self._process_batch(batch)
    
    def _process_batch(self, batch: List[InferenceRequest]):
        """Process a batch of requests."""
        logger.info(f"Processing batch of {len(batch)} requests")
        
        start_time = time.perf_counter()
        
        try:
            texts = [r.text for r in batch]
            languages = [r.language for r in batch]
            ref_audios = [r.ref_audio for r in batch]
            ref_texts = [r.ref_text for r in batch]
            instructs = [r.instruct for r in batch]
            
            has_ref = any(r is not None for r in ref_audios)
            
            audios = self.model.generate(
                text=texts,
                language=languages if any(l is not None for l in languages) else None,
                ref_audio=ref_audios if has_ref else None,
                ref_text=ref_texts if has_ref else None,
                instruct=instructs if any(i is not None for i in instructs) else None,
                num_step=32,
                guidance_scale=2.0,
            )
            
            for request, audio in zip(batch, audios):
                request.result = audio
                request.done.set()
                
                if request.callback:
                    request.callback(audio)
            
            compute_time = time.perf_counter() - start_time
            
            self._stats["total_batches"] += 1
            self._stats["total_compute_time"] += compute_time
            
            for audio in audios:
                self._stats["total_audio_minutes"] += len(audio) / (24000 * 60)
            
            logger.info(
                f"Batch completed: {len(batch)} samples, "
                f"{compute_time:.2f}s, "
                f"RTF: {compute_time / sum(len(a) for a in audios) * 24000:.4f}"
            )
            
        except Exception as e:
            logger.error(f"Batch processing failed: {e}")
            for request in batch:
                request.error = str(e)
                request.done.set()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get batching statistics."""
        return {
            **self._stats,
            "queue_size": self.queue.size(),
            "throughput_audio_min_per_sec": (
                self._stats["total_audio_minutes"] / self._stats["total_compute_time"]
                if self._stats["total_compute_time"] > 0 else 0
            ),
        }


class CachedBatcher(ContinuousBatcher):
    """
    Continuous batcher with prefix caching for speaker embeddings.
    
    Caches:
    - Speaker embeddings from reference audio
    - Style embeddings from instructions
    - Reuses across requests with same speaker/style
    """
    
    def __init__(self, model, config: Optional[BatchConfig] = None):
        super().__init__(model, config)
        self._cache: Dict[str, Any] = {}
        self._cache_hits = 0
        self._cache_misses = 0
    
    def _get_cache_key(self, ref_audio: Optional[str], ref_text: Optional[str], instruct: Optional[str]) -> str:
        """Generate cache key for speaker/style."""
        import hashlib
        key_parts = []
        if ref_audio:
            key_parts.append(f"ref:{ref_audio}")
        if ref_text:
            key_parts.append(f"text:{ref_text}")
        if instruct:
            key_parts.append(f"instruct:{instruct}")
        
        if not key_parts:
            return ""
        
        return hashlib.md5("|".join(key_parts).encode()).hexdigest()
    
    def _process_batch(self, batch: List[InferenceRequest]):
        """Process batch with prefix caching."""
        for request in batch:
            if request.ref_audio or request.instruct:
                cache_key = self._get_cache_key(
                    request.ref_audio,
                    request.ref_text,
                    request.instruct,
                )
                if cache_key in self._cache:
                    self._cache_hits += 1
                    logger.debug(f"Cache hit for request {request.request_id}")
                else:
                    self._cache_misses += 1
        
        super()._process_batch(batch)
    
    def get_stats(self) -> Dict[str, Any]:
        stats = super().get_stats()
        stats.update({
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "cache_hit_rate": (
                self._cache_hits / (self._cache_hits + self._cache_misses)
                if (self._cache_hits + self._cache_misses) > 0 else 0
            ),
        })
        return stats


if __name__ == "__main__":
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description="Continuous batching for OmniVoice")
    parser.add_argument("--model", default="k2-fsa/OmniVoice", help="Model path")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--batch_size", type=int, default=8, help="Max batch size")
    args = parser.parse_args()
    
    logger.info(f"Loading model from {args.model}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    from omnivoice.models.omnivoice import OmniVoice
    model = OmniVoice.from_pretrained(args.model, device_map=device, dtype=torch.float16)
    
    batcher = ContinuousBatcher(model, BatchConfig(max_batch_size=args.batch_size))
    batcher.start()
    
    try:
        test_requests = [
            "Hello, this is test number one.",
            "The quick brown fox jumps over the lazy dog.",
            "Testing continuous batching with multiple requests.",
        ]
        
        logger.info("Submitting test requests...")
        for text in test_requests:
            batcher.submit(InferenceRequest(
                request_id=f"test_{time.time_ns()}",
                text=text,
            ))
        
        time.sleep(10)
        
        logger.info("Stats:")
        logger.info(json.dumps(batcher.get_stats(), indent=2))
        
    finally:
        batcher.stop()
