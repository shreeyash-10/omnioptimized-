#!/usr/bin/env python3
"""
Complete LiveKit Agent Example with OmniVoice TTS

This shows a full voice agent that uses OmniVoice for TTS.

Requirements:
    pip install livekit livekit-agents sounddevice

Run:
    python livekit_agent_example.py
"""

import asyncio
import logging
from dotenv import load_dotenv
import os

load_dotenv()

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    WorkerOptions,
    cli,
    llm,
    stt,
    tts,
)
from livekit.plugins import openai, silero

from livekit_tts_omnivoice import OmniVoiceTTS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VoiceAgent(Agent):
    """
    Voice agent that listens and responds using OmniVoice TTS.
    """
    
    def __init__(self):
        super().__init__(
            instructions="""You are a helpful voice assistant. 
            Respond naturally and conversationally to the user's questions.
            Keep responses concise and clear for voice interaction.""",
        )
    
    async def on_user_turn_completed(self, chat_ctx, new_chat_ctx):
        """Called when user finishes speaking."""
        logger.info("User turn completed, generating response...")
        
        # Get the user's message
        user_msg = new_chat_ctx.items[-1].text_content if new_chat_ctx.items else ""
        logger.info(f"User said: {user_msg}")
        
        # Generate response text (using LLM)
        # In a real agent, this would use an LLM to generate the response
        response_text = f"You said: {user_msg}. This is a test response."
        
        # Stream audio back to user
        logger.info(f"Synthesizing: {response_text}")
        
        stream = self.tts.synthesize(response_text)
        
        async for event in stream:
            if event.type == tts.SynthesisEventType.AUDIO_RECEIVED:
                for frame in event.audio:
                    await self.session.say(frame)


async def entrypoint(ctx: JobContext):
    """
    Main entry point for the agent.
    """
    logger.info("Starting Voice Agent...")
    
    # Create TTS
    tts = OmniVoiceTTS(
        api_url=os.getenv("TTS_API_URL", None),  # Use remote API if set
    )
    
    # Create STT (Speech-to-Text)
    stt_plugin = openai.STT()  # Requires OPENAI_API_KEY
    
    # Create VAD (Voice Activity Detection)
    vad = silero.VAD.load()
    
    # Create agent session
    session = AgentSession(
        agent=VoiceAgent(),
        stt=stt_plugin,
        tts=tts,
        vad=vad,
    )
    
    # Connect to room
    await ctx.connect()
    
    # Start session
    await session.start()
    
    logger.info("Agent ready!")
    
    # Wait for user
    await session.wait_for_user()
    
    # Keep running
    await asyncio.Event().wait()


# Alternative: Simple CLI test
async def cli_test():
    """Test TTS locally without LiveKit."""
    import sounddevice as sd
    
    logger.info("Testing OmniVoice TTS...")
    
    tts = OmniVoiceTTS()
    
    while True:
        text = input("\nEnter text (or 'quit'): ")
        if text.lower() == 'quit':
            break
        
        logger.info(f"Synthesizing: {text}")
        stream = tts.synthesize(text)
        
        audio_chunks = []
        
        async for event in stream:
            if event.type == tts.SynthesisEventType.AUDIO_RECEIVED:
                for frame in event.audio:
                    import numpy as np
                    audio = np.frombuffer(frame.data, dtype=np.float32)
                    audio_chunks.append(audio)
        
        if audio_chunks:
            full_audio = np.concatenate(audio_chunks)
            logger.info(f"Playing {len(full_audio) / 24000:.2f}s audio")
            sd.play(full_audio, 24000)
            sd.wait()
    
    logger.info("Done!")


# Alternative: WebSocket to LiveKit bridge
async def websocket_to_livekit():
    """
    Bridge between WebSocket TTS server and LiveKit room.
    
    Flow:
        LLM → WebSocket TTS Server → LiveKit Room Audio
    """
    import aiohttp
    import websockets
    
    livekit_room = None  # Your LiveKit room connection
    ws_url = "ws://localhost:8000/ws/stream"
    
    async def stream_to_livekit(text: str):
        """Stream TTS audio to LiveKit room."""
        async with websockets.connect(ws_url) as ws:
            request = {
                "text": text,
                "num_steps": 16,
            }
            
            await ws.send(request)
            
            import base64
            import io
            import soundfile as sf
            
            while True:
                data = await ws.recv()
                chunk = eval(data)  # Parse JSON
                
                # Decode audio
                audio_bytes = base64.b64decode(chunk["audio_base64"])
                buffer = io.BytesIO(audio_bytes)
                audio_np, _ = sf.read(buffer, dtype="float32")
                
                # Create LiveKit audio frame
                frame = rtc.AudioFrame(
                    data=audio_np.tobytes(),
                    sample_rate=24000,
                    num_channels=1,
                    samples_per_channel=len(audio_np),
                )
                
                # Publish to room (if connected)
                if livekit_room:
                    await livekit_room.local_participant.publish_audio(frame)
                
                if chunk["is_final"]:
                    break
    
    # Example usage
    await stream_to_livekit("Hello from LiveKit!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        # Run CLI test
        asyncio.run(cli_test())
    else:
        # Run LiveKit agent
        cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
