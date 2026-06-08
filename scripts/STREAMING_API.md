# OmniVoice Streaming API

Production-ready streaming TTS server with optimal TTFT.

## Quick Start

```bash
# Start server (port 8000)
cd ~/autoresearch-inference/scripts
python serve_streaming.py

# Start with custom port/warmup
python serve_streaming.py --port 8080 --warmup 10
```

## Endpoints

### 1. Health Check

```bash
curl http://localhost:8000/health
```

### 2. Non-Streaming Generation

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hello, this is a test.",
    "language": "hindi",
    "num_steps": 16,
    "guidance_scale": 2.0
  }'
```

Response:
```json
{
  "audio_base64": "UklGRi...",
  "sample_rate": 24000,
  "duration_s": 2.5,
  "ttft_ms": 650,
  "total_ms": 650
}
```

### 3. HTTP Streaming (NDJSON)

```bash
curl -X POST http://localhost:8000/generate/stream \
  -H "Content-Type: application/json" \
  -d '{
    "text": "First sentence. Second sentence. Third sentence.",
    "language": "hindi"
  }'
```

Response stream:
```json
{"chunk_index": 0, "audio_base64": "...", "elapsed_ms": 650, "is_final": false}
{"chunk_index": 1, "audio_base64": "...", "elapsed_ms": 1200, "is_final": false}
{"chunk_index": 2, "audio_base64": "...", "elapsed_ms": 1800, "is_final": true}
```

### 4. WebSocket Streaming

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/stream');

ws.onopen = () => {
  ws.send(JSON.stringify({
    text: "Hello from websocket",
    num_steps: 16
  }));
};

ws.onmessage = (event) => {
  const chunk = JSON.parse(event.data);
  console.log(`Chunk ${chunk.chunk_index}: ${chunk.elapsed_ms}ms`);
  // Play audio from chunk.audio_base64
};
```

## Python Client SDK

```python
from client_sdk import OmniVoiceClient

async def main():
    client = OmniVoiceClient("http://localhost:8000")
    
    # Non-streaming
    response = await client.generate(
        text="Hello world",
        language="hindi",
        num_steps=16
    )
    print(f"Generated in {response.total_ms}ms")
    
    # Streaming HTTP
    async for chunk in client.generate_stream("Long text here..."):
        print(f"Chunk {chunk.chunk_index}: {chunk.elapsed_ms}ms")
        # chunk.audio is numpy array ready to play
    
    await client.close()

import asyncio
asyncio.run(main())
```

## TypeScript/JavaScript Client SDK

```typescript
import { OmniVoiceClient } from './omnivoice-client';

const client = new OmniVoiceClient('http://localhost:8000');

// Non-streaming
const result = await client.generate('Hello world', { language: 'hindi' });
await client.playAudio(result.audio, result.sample_rate);

// Streaming
for await (const chunk of client.generateStream('Long text...')) {
  console.log(`Chunk ${chunk.chunk_index}: ${chunk.elapsed_ms}ms`);
  await client.playAudio(chunk.audio, chunk.sample_rate);
}
```

## Performance Tuning

| num_steps | Speed | Quality | Use Case |
|-----------|-------|---------|----------|
| 2 | Fastest | Lower | Real-time apps |
| 8 | Fast | Good | Production |
| 16 | Medium | High | High-quality |
| 32 | Slow | Best | Final output |

## Integration Examples

### FastAPI Backend

```python
from fastapi import FastAPI
from client_sdk import OmniVoiceClient

app = FastAPI()
tts_client = OmniVoiceClient("http://tts-server:8000")

@app.post("/speak")
async def speak(text: str):
    result = await tts_client.generate(text)
    return {"audio": base64_encode(result.audio)}

@app.get("/stream")
async def stream_speech(text: str):
    async def generate():
        async for chunk in tts_client.generate_stream(text):
            yield encode_chunk(chunk)
    return StreamingResponse(generate())
```

### React Frontend

```tsx
import { OmniVoiceClient } from './omnivoice-client';

const client = new OmniVoiceClient('/api/tts');

function SpeechButton({ text }) {
  const handleSpeak = async () => {
    for await (const chunk of client.generateStream(text)) {
      await client.playAudio(chunk.audio, chunk.sample_rate);
    }
  };
  
  return <button onClick={handleSpeak}>Speak</button>;
}
```

## Architecture

```
┌─────────────┐
│   Client    │
│  (SDK/WS)   │
└──────┬──────┘
       │
       ▼
┌─────────────────────────────┐
│   FastAPI Server            │
│   - POST /generate           │
│   - POST /generate/stream    │
│   - WS   /ws/stream          │
└──────┬──────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│   OmniVoice Model           │
│   - Warmup on startup       │
│   - Text-chunk streaming    │
│   - num_steps optimization  │
└─────────────────────────────┘
```

## Metrics to Monitor

- **TTFT** (Time to First Token): Target <600ms
- **Total Gen Time**: Depends on text length
- **GPU Memory**: Monitor OOM
- **Throughput**: Requests per second
