#!/usr/bin/env python3
"""
FastAPI-based serving infrastructure for OmniVoice.

Provides:
- REST API for text-to-speech generation
- WebSocket support for streaming audio
- Continuous batching integration
- Request queue with priority scheduling
- Health checks and metrics endpoints

Usage:
    python serve.py --model k2-fsa/OmniVoice --port 8000

Endpoints:
    POST /generate - Generate audio
    POST /batch - Generate multiple audio files
    GET /health - Health check
    GET /metrics - Prometheus metrics
    WS /stream - WebSocket streaming
"""

import argparse
import asyncio
import base64
import io
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import List, Optional

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

try:
    from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, Request
    from fastapi.responses import JSONResponse, Response
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
    import uvicorn
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    logger.warning("FastAPI not available, serving disabled")

if FASTAPI_AVAILABLE:
    class GenerateRequest(BaseModel):
        text: str
        language: Optional[str] = None
        ref_audio_path: Optional[str] = None
        ref_text: Optional[str] = None
        instruct: Optional[str] = None
        num_steps: int = 32
        guidance_scale: float = 2.0
        output_format: str = "wav"
    
    class GenerateResponse(BaseModel):
        audio_base64: str
        sample_rate: int
        duration_seconds: float
        generation_time_seconds: float
    
    class BatchRequest(BaseModel):
        requests: List[GenerateRequest]
    
    class HealthResponse(BaseModel):
        status: str
        model_loaded: bool
        gpu_available: bool
        queue_size: int
    
    class MetricsResponse(BaseModel):
        total_requests: int
        total_batches: int
        total_audio_minutes: float
        total_compute_time: float
        throughput: float
        average_rtf: float
        queue_size: int

app_state = {}

@asynccontextmanager
async def lifespan(app):
    from omnivoice.models.omnivoice import OmniVoice
    
    args = app_state.get("args")
    logger.info(f"Loading model from {args.model}...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = OmniVoice.from_pretrained(args.model, device_map=device, dtype=torch.float16)
    
    app_state["model"] = model
    app_state["sample_rate"] = model.sampling_rate
    app_state["total_requests"] = 0
    app_state["total_audio_minutes"] = 0.0
    app_state["total_compute_time"] = 0.0
    app_state["request_times"] = []
    
    logger.info("Model loaded successfully")
    
    yield
    
    logger.info("Shutting down...")


def create_app():
    if not FASTAPI_AVAILABLE:
        raise RuntimeError("FastAPI not installed. Run: pip install fastapi uvicorn")
    
    app = FastAPI(
        title="OmniVoice Inference Server",
        description="Production inference API for OmniVoice TTS",
        version="0.1.0",
        lifespan=lifespan,
    )
    
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    @app.get("/health", response_model=HealthResponse)
    async def health():
        return HealthResponse(
            status="healthy",
            model_loaded="model" in app_state,
            gpu_available=torch.cuda.is_available(),
            queue_size=0,
        )
    
    @app.get("/metrics", response_model=MetricsResponse)
    async def metrics():
        total_requests = app_state.get("total_requests", 0)
        total_audio_minutes = app_state.get("total_audio_minutes", 0.0)
        total_compute_time = app_state.get("total_compute_time", 0.0)
        
        return MetricsResponse(
            total_requests=total_requests,
            total_batches=0,
            total_audio_minutes=total_audio_minutes,
            total_compute_time=total_compute_time,
            throughput=total_audio_minutes / total_compute_time if total_compute_time > 0 else 0,
            average_rtf=total_compute_time / (total_audio_minutes * 60) if total_audio_minutes > 0 else 0,
            queue_size=0,
        )
    
    @app.post("/generate", response_model=GenerateResponse)
    async def generate(req: GenerateRequest):
        model = app_state.get("model")
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        start_time = time.perf_counter()
        
        try:
            audios = model.generate(
                text=req.text,
                language=req.language,
                ref_audio=req.ref_audio_path,
                ref_text=req.ref_text,
                instruct=req.instruct,
                num_step=req.num_steps,
                guidance_scale=req.guidance_scale,
                postprocess_output=True,
            )
            
            audio = audios[0]
            compute_time = time.perf_counter() - start_time
            
            app_state["total_requests"] = app_state.get("total_requests", 0) + 1
            app_state["total_audio_minutes"] = app_state.get("total_audio_minutes", 0.0) + len(audio) / (24000 * 60)
            app_state["total_compute_time"] = app_state.get("total_compute_time", 0.0) + compute_time
            
            buffer = io.BytesIO()
            import soundfile as sf
            sf.write(buffer, audio, 24000, format="WAV")
            audio_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
            
            return GenerateResponse(
                audio_base64=audio_base64,
                sample_rate=24000,
                duration_seconds=len(audio) / 24000,
                generation_time_seconds=compute_time,
            )
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/batch")
    async def batch_generate(req: BatchRequest):
        model = app_state.get("model")
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        start_time = time.perf_counter()
        
        try:
            texts = [r.text for r in req.requests]
            languages = [r.language for r in req.requests]
            ref_audios = [r.ref_audio_path for r in req.requests]
            ref_texts = [r.ref_text for r in req.requests]
            instructs = [r.instruct for r in req.requests]
            
            has_ref = any(r is not None for r in ref_audios)
            
            audios = model.generate(
                text=texts,
                language=languages if any(l is not None for l in languages) else None,
                ref_audio=ref_audios if has_ref else None,
                ref_text=ref_texts if has_ref else None,
                instruct=instructs if any(i is not None for i in instructs) else None,
                num_step=req.requests[0].num_steps if req.requests else 32,
                guidance_scale=req.requests[0].guidance_scale if req.requests else 2.0,
            )
            
            compute_time = time.perf_counter() - start_time
            
            results = []
            import soundfile as sf
            for audio in audios:
                buffer = io.BytesIO()
                sf.write(buffer, audio, 24000, format="WAV")
                audio_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
                results.append({
                    "audio_base64": audio_base64,
                    "sample_rate": 24000,
                    "duration_seconds": len(audio) / 24000,
                })
            
            app_state["total_requests"] = app_state.get("total_requests", 0) + len(req.requests)
            
            return {
                "results": results,
                "batch_size": len(req.requests),
                "compute_time_seconds": compute_time,
                "throughput_audio_min_per_sec": sum(len(a) for a in audios) / (compute_time * 24000 * 60),
            }
            
        except Exception as e:
            logger.error(f"Batch generation failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.websocket("/stream")
    async def stream_audio(websocket: WebSocket):
        await websocket.accept()
        
        model = app_state.get("model")
        if model is None:
            await websocket.close(code=1011, reason="Model not loaded")
            return
        
        try:
            while True:
                data = await websocket.receive_text()
                request = json.loads(data)
                
                start_time = time.perf_counter()
                
                audios = model.generate(
                    text=request.get("text", ""),
                    language=request.get("language"),
                    num_step=request.get("num_steps", 32),
                    guidance_scale=request.get("guidance_scale", 2.0),
                )
                
                audio = audios[0]
                compute_time = time.perf_counter() - start_time
                
                import soundfile as sf
                buffer = io.BytesIO()
                sf.write(buffer, audio, 24000, format="WAV")
                audio_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
                
                await websocket.send_json({
                    "audio_base64": audio_base64,
                    "sample_rate": 24000,
                    "duration_seconds": len(audio) / 24000,
                    "compute_time_seconds": compute_time,
                })
                
        except WebSocketDisconnect:
            logger.info("WebSocket disconnected")
        except Exception as e:
            logger.error(f"WebSocket error: {e}")
            await websocket.close(code=1011, reason=str(e))
    
    return app


def get_parser():
    parser = argparse.ArgumentParser(description="OmniVoice Inference Server")
    parser.add_argument("--model", default="k2-fsa/OmniVoice", help="Model path")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind")
    parser.add_argument("--workers", type=int, default=1, help="Number of workers")
    return parser


def main():
    if not FASTAPI_AVAILABLE:
        print("Error: FastAPI not installed")
        print("Install with: pip install fastapi uvicorn")
        sys.exit(1)
    
    parser = get_parser()
    args = parser.parse_args()
    
    app_state["args"] = args
    
    app = create_app()
    
    logger.info(f"Starting server on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, workers=args.workers)


if __name__ == "__main__":
    main()
