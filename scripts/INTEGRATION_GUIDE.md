# Integration Guide

## Accessing the Endpoint

### Option 1: Local Server (Development)

```bash
# Start server on your machine
python ~/autoresearch-inference/scripts/serve_streaming.py --port 8000

# Access from same machine
curl http://localhost:8000/health

# Access from another machine on same network
curl http://YOUR_IP:8000/health
```

### Option 2: Remote Server (Production)

Deploy on a GPU server (AWS/GCP/Azure):

```bash
# On your GPU server
python serve_streaming.py --host 0.0.0.0 --port 8000

# Access from anywhere
curl http://YOUR_SERVER_IP:8000/health
```

### Option 3: Public URL with Tunnel

```bash
# Start server
python serve_streaming.py --port 8000

# Create public tunnel (ngrok, cloudflare tunnel, etc.)
ngrok http 8000

# Use the ngrok URL
curl https://abc123.ngrok.io/health
```

---

## Integration Methods

### 1. Direct HTTP/REST

**Client → TTS API → Client**

```python
# From any Python app
import aiohttp
import base64

async def get_tts(text: str) -> bytes:
    async with aiohttp.ClientSession() as session:
        resp = await session.post(
            "http://YOUR_SERVER:8000/generate",
            json={"text": text, "num_steps": 16}
        )
        data = await resp.json()
        return base64.b64decode(data["audio_base64"])
```

### 2. LiveKit Agent Integration

**LiveKit Agent → OmniVoice TTS → LiveKit Room**

```python
from livekit_tts_omnivoice import OmniVoiceTTS

# In your LiveKit agent
async def entrypoint(ctx: JobContext):
    tts = OmniVoiceTTS(api_url="http://YOUR_SERVER:8000")
    
    session = AgentSession(agent=YourAgent(), tts=tts)
    await session.start()
```

### 3. WebSocket Real-time

**WebSocket Client ↔ TTS Server**

```javascript
// Browser/WebSocket client
const ws = new WebSocket('ws://YOUR_SERVER:8000/ws/stream');

ws.onopen = () => {
  ws.send(JSON.stringify({ text: "Hello!" }));
};

ws.onmessage = (event) => {
  const chunk = JSON.parse(event.data);
  playAudio(chunk.audio_base64);  // Your player
};
```

---

## LiveKit Integration

### Architecture

```
┌──────────────┐
│              │
│   User       │
│   (Browser)  │
│              │
└──────┬───────┘
       │ WebRTC
       ▼
┌──────────────┐
│              │
│  LiveKit     │  ← Real-time audio/video
│  Cloud       │
│              │
└──────┬───────┘
       │
       ▼
┌──────────────┐     HTTP/WS      ┌──────────────┐
│              ├─────────────────►│              │
│ LiveKit      │                  │  OmniVoice   │
│ Agent        │                  │  TTS API     │
│ (Python)     │◄─────────────────┤  (GPU)       │
│              │   Audio Stream   │              │
└──────────────┘                  └──────────────┘
```

### Method A: Agent-Embedded (Recommended)

The TTS runs inside the LiveKit agent process:

```python
from livekit_tts_omnivoice import OmniVoiceTTS

class MyAgent(Agent):
    def __init__(self):
        super().__init__(
            tts=OmniVoiceTTS()  # Runs locally in agent
        )
```

**Pros**: Simpler, direct model access, lower latency
**Cons**: Agent needs GPU

### Method B: Remote API

Agent calls TTS API:

```python
class MyAgent(Agent):
    def __init__(self):
        super().__init__(
            tts=OmniVoiceTTS(api_url="http://tts-server:8000")
        )
```

**Pros**: Agent can run on CPU, TTS scales separately
**Cons**: Network latency

---

## Quickstart Commands

### 1. Start TTS Server

```bash
# On GPU machine
cd ~/autoresearch-inference/scripts
python serve_streaming.py --port 8000
```

### 2. Test with curl

```bash
# Health check
curl http://localhost:8000/health

# Generate audio
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello world"}' \
  | jq -r '.audio_base64' | base64 -d > test.wav
```

### 3. Test with Python SDK

```bash
python ~/autoresearch-inference/scripts/test_streaming.py
```

### 4. Use in LiveKit Agent

```python
# In your agent code
from livekit_tts_omnivoice import OmniVoiceTTS

tts = OmniVoiceTTS(api_url="http://YOUR_SERVER:8000")

# Stream audio
stream = tts.synthesize("Hello from LiveKit!")
async for event in stream:
    # Send to room
    pass
```

---

## Production Setup

### AWS/GCP Example

```bash
# 1. Launch GPU instance (e.g., g5.xlarge)

# 2. Install dependencies
pip install fastapi uvicorn soundfile torch

# 3. Start server
python serve_streaming.py --host 0.0.0.0 --port 8000

# 4. Configure security group to allow port 8000

# 5. Test from your machine
curl http://YOUR_INSTANCE_IP:8000/health
```

### Docker (Optional)

```dockerfile
FROM python:3.11-slim

RUN pip install fastapi uvicorn soundfile torch

COPY serve_streaming.py /app/
WORKDIR /app

EXPOSE 8000
CMD ["python", "serve_streaming.py", "--host", "0.0.0.0"]
```

```bash
docker build -t omnivoice-tts .
docker run -p 8000:8000 --gpus all omnivoice-tts
```

---

## Client Library Usage

### Python

```python
from client_sdk import OmniVoiceClient

client = OmniVoiceClient("http://localhost:8000")

# Non-streaming
result = await client.generate("Hello")

# Streaming
async for chunk in client.generate_stream("Long text"):
    play(chunk.audio)
```

### JavaScript/TypeScript

```typescript
import { OmniVoiceClient } from './omnivoice-client';

const client = new OmniVoiceClient('http://localhost:8000');

// Non-streaming
const result = await client.generate('Hello');

// Streaming
for await (const chunk of client.generateStream('Long text')) {
  await client.playAudio(chunk.audio);
}
```

---

## Next Steps

1. **Start the server**: `python serve_streaming.py`
2. **Test locally**: `python test_streaming.py`
3. **Deploy to production** or **use ngrok** for public URL
4. **Integrate in your app** using the SDK or direct HTTP calls
5. **Optional**: Integrate with LiveKit using the plugin
