// OmniVoice TTS Client - JavaScript/TypeScript SDK

/**
 * Usage:
 *   import { OmniVoiceClient } from './omnivoice-client';
 *   
 *   const client = new OmniVoiceClient('http://localhost:8000');
 *   
 *   // Non-streaming
 *   const result = await client.generate('Hello world');
 *   playAudio(result.audio);
 *   
 *   // Streaming
 *   for await (const chunk of client.generateStream('Long text...')) {
 *     playAudio(chunk.audio);
 *   }
 */

interface GenerateRequest {
  text: string;
  language?: string;
  num_steps?: number;
  guidance_scale?: number;
}

interface AudioChunk {
  chunk_index: number;
  audio: ArrayBuffer;
  sample_rate: number;
  duration_s: number;
  elapsed_ms: number;
  is_final: boolean;
}

interface GenerationResponse {
  audio: ArrayBuffer;
  sample_rate: number;
  duration_s: number;
  ttft_ms: number;
  total_ms: number;
}

export class OmniVoiceClient {
  private baseUrl: string;
  private wsUrl: string;
  private ws: WebSocket | null = null;

  constructor(baseUrl: string = 'http://localhost:8000') {
    this.baseUrl = baseUrl.replace(/\/$/, '');
    this.wsUrl = baseUrl.replace('http://', 'ws://').replace('https://', 'wss://');
  }

  async health(): Promise<{ status: string; model_loaded: boolean; gpu_available: boolean }> {
    const response = await fetch(`${this.baseUrl}/health`);
    return response.json();
  }

  /**
   * Non-streaming generation
   */
  async generate(
    text: string,
    options: {
      language?: string;
      num_steps?: number;
      guidance_scale?: number;
    } = {}
  ): Promise<GenerationResponse> {
    const response = await fetch(`${this.baseUrl}/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text,
        language: options.language,
        num_steps: options.num_steps ?? 16,
        guidance_scale: options.guidance_scale ?? 2.0,
      }),
    });

    const data = await response.json();
    const audio = this.base64ToArrayBuffer(data.audio_base64);

    return {
      audio,
      sample_rate: data.sample_rate,
      duration_s: data.duration_s,
      ttft_ms: data.ttft_ms,
      total_ms: data.total_ms,
    };
  }

  /**
   * Streaming generation over HTTP (NDJSON)
   */
  async *generateStream(
    text: string,
    options: {
      language?: string;
      num_steps?: number;
      guidance_scale?: number;
    } = {}
  ): AsyncGenerator<AudioChunk> {
    const response = await fetch(`${this.baseUrl}/generate/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text,
        language: options.language,
        num_steps: options.num_steps ?? 16,
        guidance_scale: options.guidance_scale ?? 2.0,
        chunk_sentences: true,
      }),
    });

    const reader = response.body?.getReader();
    if (!reader) throw new Error('No response body');

    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (!line.trim()) continue;

        const data = JSON.parse(line);
        const audio = this.base64ToArrayBuffer(data.audio_base64);

        yield {
          chunk_index: data.chunk_index,
          audio,
          sample_rate: data.sample_rate,
          duration_s: data.chunk_duration_s,
          elapsed_ms: data.elapsed_ms,
          is_final: data.is_final,
        };
      }
    }
  }

  /**
   * Connect to WebSocket for efficient multi-request streaming
   */
  connectWebSocket(): Promise<void> {
    return new Promise((resolve, reject) => {
      this.ws = new WebSocket(`${this.wsUrl}/ws/stream`);
      this.ws.onopen = () => resolve();
      this.ws.onerror = (err) => reject(err);
    });
  }

  /**
   * Stream via WebSocket
   */
  async *streamWebSocket(
    text: string,
    options: {
      language?: string;
      num_steps?: number;
      guidance_scale?: number;
    } = {}
  ): AsyncGenerator<AudioChunk> {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      await this.connectWebSocket();
    }

    return new Promise((resolve) => {
      const chunks: AudioChunk[] = [];
      
      this.ws!.send(JSON.stringify({
        text,
        language: options.language,
        num_steps: options.num_steps ?? 16,
        guidance_scale: options.guidance_scale ?? 2.0,
      }));

      this.ws!.onmessage = (event) => {
        const data = JSON.parse(event.data);
        const audio = this.base64ToArrayBuffer(data.audio_base64);

        chunks.push({
          chunk_index: data.chunk_index,
          audio,
          sample_rate: data.sample_rate,
          duration_s: data.chunk_duration_s,
          elapsed_ms: data.elapsed_ms,
          is_final: data.is_final,
        });

        if (data.is_final) {
          resolve(chunks);
        }
      };
    });
  }

  /**
   * Play audio in browser
   */
  async playAudio(audioData: ArrayBuffer, sampleRate: number = 24000): Promise<void> {
    const audioContext = new AudioContext({ sampleRate });
    const audioBuffer = await audioContext.decodeAudioData(audioData);
    
    const source = audioContext.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(audioContext.destination);
    source.start();
    
    return new Promise((resolve) => {
      source.onended = () => resolve();
    });
  }

  private base64ToArrayBuffer(base64: string): ArrayBuffer {
    const binaryString = atob(base64);
    const bytes = new Uint8Array(binaryString.length);
    for (let i = 0; i < binaryString.length; i++) {
      bytes[i] = binaryString.charCodeAt(i);
    }
    return bytes.buffer;
  }

  close(): void {
    this.ws?.close();
  }
}

// Usage example
async function example() {
  const client = new OmniVoiceClient('http://localhost:8000');

  // Check health
  const health = await client.health();
  console.log('Health:', health);

  // Non-streaming
  const result = await client.generate('Hello world', { language: 'hindi' });
  console.log(`Generated ${result.duration_s}s in ${result.total_ms}ms`);
  await client.playAudio(result.audio, result.sample_rate);

  // Streaming
  for await (const chunk of client.generateStream('This is a longer text that will be streamed.', { language: 'hindi' })) {
    console.log(`Chunk ${chunk.chunk_index}: ${chunk.elapsed_ms}ms`);
    await client.playAudio(chunk.audio, chunk.sample_rate);
  }

  client.close();
}
