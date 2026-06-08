#!/usr/bin/env python3
"""
Streaming API Server for OmniVoice.

Provides:
- REST endpoint for normal generation
- WebSocket endpoint for streaming chunks
- Proper warmup on startup
- TTFT monitoring

Usage:
    python serve_streaming.py --port 8000

Endpoints:
    POST /generate          - Normal generation
    POST /generate/stream  - Streaming (text-chunked)
    WS   /ws/stream        - WebSocket streaming
    GET  /health           - Health check
"""

import argparse
import asyncio
import base64
import io
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Global state
model = None
sampling_rate = 24000


@dataclass
class GenerationResult:
    audio: np.ndarray
    ttft_ms: float
    total_ms: float
    audio_duration_s: float


class GenerateRequest(BaseModel):
    text: str
    language: Optional[str] = None
    num_steps: int = 16
    guidance_scale: float = 2.0


class StreamRequest(BaseModel):
    text: str
    language: Optional[str] = None
    num_steps: int = 16
    guidance_scale: float = 2.0
    chunk_sentences: bool = True


class GenerateResponse(BaseModel):
    audio_base64: str
    sample_rate: int
    duration_s: float
    ttft_ms: float
    total_ms: float


class StreamChunkResponse(BaseModel):
    chunk_index: int
    audio_base64: str
    sample_rate: int
    chunk_duration_s: float
    elapsed_ms: float
    is_final: bool


def load_model():
    """Load the OmniVoice model."""
    global model, sampling_rate
    
    from omnivoice.models.omnivoice import OmniVoice
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading model on {device}...")
    
    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice",
        device_map=device,
        dtype=torch.float16
    )
    sampling_rate = model.sampling_rate
    logger.info("Model loaded successfully")


def warmup(warmup_runs: int = 5):
    """Warmup the model with dummy requests."""
    logger.info(f"Running {warmup_runs} warmup iterations...")
    
    for i in range(warmup_runs):
        start = time.perf_counter()
        _ = model.generate(text="Hello world", num_step=16)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        logger.info(f"Warmup {i+1}/{warmup_runs}: {elapsed:.0f}ms")
    
    logger.info("Warmup complete")


def generate_normal(text: str, language: Optional[str], num_steps: int, guidance_scale: float) -> GenerationResult:
    """Normal non-streaming generation."""
    start = time.perf_counter()
    
    audio = model.generate(
        text=text,
        language=language,
        num_step=num_steps,
        guidance_scale=guidance_scale,
    )[0]
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    total_ms = (time.perf_counter() - start) * 1000
    audio_duration = len(audio) / sampling_rate
    
    return GenerationResult(
        audio=audio,
        ttft_ms=total_ms,  # Same for non-streaming
        total_ms=total_ms,
        audio_duration_s=audio_duration,
    )


def generate_stream_chunks(
    text: str,
    language: Optional[str],
    num_steps: int,
    guidance_scale: float,
    chunk_size_sentences: int = 1,
) -> List[tuple]:
    """
    Generate audio in chunks for streaming.
    
    Splits text at sentence boundaries and generates each chunk.
    Returns list of (chunk_audio, elapsed_ms) tuples.
    """
    import re
    
    # Split text into sentences
    sentences = re.split(r'([。！？.!?])', text)
    
    # Recombine sentences with their punctuation
    chunks_text = []
    current = ""
    for i, part in enumerate(sentences):
        current += part
        if i % 2 == 1:  # After punctuation
            chunks_text.append(current.strip())
            current = ""
    if current.strip():
        chunks_text.append(current.strip())
    
    if not chunks_text:
        chunks_text = [text]
    
    # Group sentences into chunks
    grouped_chunks = []
    current_group = []
    current_len = 0
    
    for sent in chunks_text:
        if current_len + len(sent) > 100 and current_group:  # ~100 chars per chunk
            grouped_chunks.append(" ".join(current_group))
            current_group = [sent]
            current_len = len(sent)
        else:
            current_group.append(sent)
            current_len += len(sent)
    
    if current_group:
        grouped_chunks.append(" ".join(current_group))
    
    # Generate each chunk
    start_total = time.perf_counter()
    results = []
    
    for i, chunk_text in enumerate(grouped_chunks):
        chunk_start = time.perf_counter()
        
        audio = model.generate(
            text=chunk_text,
            language=language,
            num_step=num_steps,
            guidance_scale=guidance_scale,
        )[0]
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        elapsed_ms = (time.perf_counter() - start_total) * 1000
        results.append((audio, elapsed_ms, i))
    
    return results


@asynccontextmanager
async def lifespan(app):
    """Application lifespan handler."""
    load_model()
    warmup(warmup_runs=5)
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="OmniVoice Streaming API",
    description="Production streaming TTS API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "gpu_available": torch.cuda.is_available(),
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    """
    Normal (non-streaming) generation.
    
    Returns full audio after generation completes.
    """
    result = generate_normal(
        text=req.text,
        language=req.language,
        num_steps=req.num_steps,
        guidance_scale=req.guidance_scale,
    )
    
    # Encode audio to base64
    buffer = io.BytesIO()
    sf.write(buffer, result.audio, sampling_rate, format="WAV")
    audio_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    
    return GenerateResponse(
        audio_base64=audio_base64,
        sample_rate=sampling_rate,
        duration_s=result.audio_duration_s,
        ttft_ms=result.ttft_ms,
        total_ms=result.total_ms,
    )


@app.post("/generate/stream")
async def generate_stream_http(req: StreamRequest):
    """
    Streaming generation over HTTP.
    
    Returns NDJSON with chunks as they're generated.
    """
    from fastapi.responses import StreamingResponse
    
    async def stream_generator():
        chunks = generate_stream_chunks(
            text=req.text,
            language=req.language,
            num_steps=req.num_steps,
            guidance_scale=req.guidance_scale,
        )
        
        for audio, elapsed_ms, idx in chunks:
            buffer = io.BytesIO()
            sf.write(buffer, audio, sampling_rate, format="WAV")
            audio_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
            
            chunk_data = StreamChunkResponse(
                chunk_index=idx,
                audio_base64=audio_base64,
                sample_rate=sampling_rate,
                chunk_duration_s=len(audio) / sampling_rate,
                elapsed_ms=elapsed_ms,
                is_final=(idx == len(chunks) - 1),
            )
            
            yield json.dumps(chunk_data.model_dump()) + "\n"
    
    return StreamingResponse(
        stream_generator(),
        media_type="application/x-ndjson",
    )


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    WebSocket streaming endpoint.
    
    Client sends:
        {
            "text": "Text to synthesize",
            "language": "hindi",
            "num_steps": 16,
            "guidance_scale": 2.0
        }
    
    Server sends chunks:
        {
            "chunk_index": 0,
            "audio_base64": "...",
            "sample_rate": 24000,
            "chunk_duration_s": 2.5,
            "elapsed_ms": 650,
            "is_final": false
        }
    """
    await websocket.accept()
    logger.info("WebSocket connected")
    
    try:
        while True:
            data = await websocket.receive_text()
            request = json.loads(data)
            
            text = request.get("text", "")
            language = request.get("language")
            num_steps = request.get("num_steps", 16)
            guidance_scale = request.get("guidance_scale", 2.0)
            
            if not text:
                await websocket.send_json({"error": "No text provided"})
                continue
            
            logger.info(f"Generating: {text[:50]}...")
            
            chunks = generate_stream_chunks(
                text=text,
                language=language,
                num_steps=num_steps,
                guidance_scale=guidance_scale,
            )
            
            for audio, elapsed_ms, idx in chunks:
                buffer = io.BytesIO()
                sf.write(buffer, audio, sampling_rate, format="WAV")
                audio_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
                
                await websocket.send_json({
                    "chunk_index": idx,
                    "audio_base64": audio_base64,
                    "sample_rate": sampling_rate,
                    "chunk_duration_s": len(audio) / sampling_rate,
                    "elapsed_ms": elapsed_ms,
                    "is_final": (idx == len(chunks) - 1),
                })
            
            logger.info(f"Sent {len(chunks)} chunks")
    
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await websocket.close(code=1011, reason=str(e))


def main():
    parser = argparse.ArgumentParser(description="OmniVoice Streaming Server")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations")
    args = parser.parse_args()
    
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
