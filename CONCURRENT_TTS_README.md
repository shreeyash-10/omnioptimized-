# Concurrent TTS Server for LiveKit

A high-performance concurrent TTS server that handles multiple simultaneous requests with automatic batching and streaming.

## Endpoints

### Server
```
http://localhost:8000
```

### HTTP Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check and server status |
| `/stats` | GET | Get server statistics |
| `/generate` | POST | Single TTS generation |
| `/generate/batch` | POST | Batch TTS generation (up to 8 texts) |

### WebSocket Endpoint

| Endpoint | Description |
|----------|-------------|
| `/tts/stream` | WebSocket streaming TTS |

## Usage Examples

### 1. Health Check
```bash
curl http://localhost:8000/health
```

### 2. Single Generation (HTTP)
```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hello दोस्तों, यह test है।",
    "num_steps": 8
  }'
```

**Response:**
```json
{
  "request_id": "uuid",
  "status": "completed",
  "audio_base64": "...",
  "sample_rate": 24000,
  "duration_s": 2.5,
  "latency_ms": 280
}
```

### 3. Batch Generation (HTTP)
```bash
curl -X POST http://localhost:8000/generate/batch \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["Hello", "World", "Testing"]
  }'
```

**Response:**
```json
{
  "status": "completed",
  "total_time_ms": 500,
  "count": 3,
  "results": [
    {"audio_base64": "...", "sample_rate": 24000, "duration_s": 1.5},
    ...
  ]
}
```

### 4. WebSocket Streaming
```python
import asyncio
import websockets
import json

async def synthesize():
    async with websockets.connect("ws://localhost:8000/tts/stream") as ws:
        await ws.send(json.dumps({
            "type": "synthesize",
            "text": "Hello world",
            "num_steps": 8
        }))
        
        while True:
            message = await ws.recv()
            data = json.loads(message)
            
            if data["type"] == "audio":
                # Process audio chunk
                audio_base64 = data["audio_base64"]
                duration = data["duration_s"]
            elif data["type"] == "done":
                break

asyncio.run(synthesize())
```

### 5. LiveKit Integration
```python
from livekit_tts_client import ConcurrentTTSClient

# Initialize client
tts = ConcurrentTTSClient("ws://localhost:8000")

# Single request
audio = await tts.synthesize("Hello world")

# Batch request
audios = await tts.batch_synthesize(["Hello", "World"])

# Use in LiveKit agent
async for event in tts.synthesize_stream("Long text here"):
    # event contains audio frame
    await room.local_participant.publish_audio(event.audio)
```

## Performance Results

### Concurrent Test (8 requests)
```
Total time: 791ms
Requests: 8
Avg per request: 99ms
Throughput: 8x faster than sequential
```

### Batch Inference Results
| Batch Size | Time/Item | Throughput | Memory |
|------------|-----------|------------|--------|
| 1 | 304ms | 7.3s/s | 1.93GB |
| 4 | 75ms | 32s/s | 2.00GB |
| 8 | 58ms | 42s/s | 2.11GB |

### TTFT Performance
| Mode | TTFT |
|------|------|
| Individual | 284ms |
| Batch (4) | 120ms effective |

## Configuration

```bash
python scripts/concurrent_tts_server.py \
  --port 8000 \
  --host 0.0.0.0 \
  --max-batch-size 8 \
  --max-wait-ms 50 \
  --num-steps 8
```

## Architecture

```
┌─────────────────┐     WebSocket      ┌────────────────────┐
│  LiveKit Agent  │ ─────────────────► │                    │
│  (Client 1)      │                    │                    │
├─────────────────┤                    │  Request Pool      │
│  LiveKit Agent  │ ─────────────────► │  (Batching)        │
│  (Client 2)      │                    │                    │
├─────────────────┤     HTTP POST      ├────────────────────┤
│  LiveKit Agent  │ ─────────────────► │  Batch Processor   │
│  (Client N)      │                    │  (GPU Inference)   │
└─────────────────┘                    ├────────────────────┤
                                       │  OmniVoice Model   │
                                       │  (CUDA FP16)        │
                                       └────────────────────┘
```

## Files

- `scripts/concurrent_tts_server.py` - Main server with WebSocket support
- `scripts/livekit_tts_client.py` - Python client for LiveKit integration
- `optimizations/continuous_batching/logic.py` - Batching logic
- `optimizations/caching/semantic_cache.py` - Response caching

## Start Server

```bash
# In tmux
tmux new -s tts_server
source /mnt/data2/venv/opt-venv/bin/activate
cd /home/ubuntu/autoresearch-inference
PYTHONPATH=/home/ubuntu/OmniVoice:$PYTHONPATH python scripts/concurrent_tts_server.py --port 8000
```

## Stop Server

```bash
tmux kill-session -t tts_server
# Or Ctrl+C in the tmux session
```
