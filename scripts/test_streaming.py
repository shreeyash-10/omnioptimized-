#!/usr/bin/env python3
"""Quick test of streaming server."""

import asyncio
import sys
sys.path.insert(0, '/home/ubuntu/autoresearch-inference/scripts')

from client_sdk import OmniVoiceClient


async def test_server():
    client = OmniVoiceClient("http://localhost:8000")
    
    # Health check
    try:
        health = await client.health()
        print(f"✓ Server healthy: {health}")
    except Exception as e:
        print(f"✗ Server not reachable: {e}")
        print("\nStart with: python ~/autoresearch-inference/scripts/serve_streaming.py")
        return
    
    # Test non-streaming
    print("\n--- Non-Streaming Test ---")
    result = await client.generate(
        text="Hello, this is a test.",
        num_steps=16
    )
    print(f"✓ Generated {result.duration_s:.2f}s in {result.total_ms:.0f}ms")
    print(f"  TTFT: {result.ttft_ms:.0f}ms")
    
    # Test streaming
    print("\n--- Streaming Test ---")
    text = "This is sentence one. And this is sentence two. Here is sentence three."
    
    chunks = []
    async for chunk in client.generate_stream(text, num_steps=16):
        chunks.append(chunk)
        print(f"  Chunk {chunk.chunk_index}: {chunk.elapsed_ms:.0f}ms, {chunk.duration_s:.2f}s")
    
    if chunks:
        ttft = chunks[0].elapsed_ms
        total = chunks[-1].elapsed_ms
        print(f"✓ Streamed {len(chunks)} chunks, TTFT: {ttft:.0f}ms, Total: {total:.0f}ms")
    
    await client.close()
    print("\n✓ All tests passed!")


if __name__ == "__main__":
    asyncio.run(test_server())
