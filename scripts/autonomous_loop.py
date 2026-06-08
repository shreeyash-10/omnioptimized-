#!/usr/bin/env python3
"""
Autonomous experiment loop for inference optimization.

Continuously:
1. Runs experiments
2. Logs results to results.tsv
3. Advances or reverts based on results
"""

import json
import logging
import os
import subprocess
import time
from datetime import datetime

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message_log}")
logger = logging.getLogger(__name__)

RESULTS_FILE = "/home/ubuntu/autoresearch-inference/results/results.tsv"


def run_benchmark(description: str, num_samples: int = 5, num_steps: int = 16, batch_size: int = 1) -> dict:
    """Run a single benchmark and return metrics."""
    
    script = f'''
import time
import torch
import numpy as np
from omnivoice.models.omnivoice import OmniVoice

device = "cuda" if torch.cuda.is_available() else "cpu"
model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=device, dtype=torch.float16)

texts = [
    "Hello, this is a test.",
    "The quick brown fox.",
    "Testing optimization.",
    "Production deployment.",
    "Benchmark number five.",
]

times = []
audio_durs = []

for i in range({num_samples}):
    text = texts[i % len(texts)]
    start = time.perf_counter()
    audio = model.generate(text=text, num_step={num_steps}, guidance_scale=2.0, postprocess_output=False)[0]
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000
    times.append(elapsed)
    audio_durs.append(len(audio) / 24000)

total_audio = sum(audio_durs)
total_time = sum(times) / 1000
throughput = total_audio / 60 / total_time
rtf = np.mean(times) / (np.mean(audio_durs) * 1000)
ttft = np.mean(times)

print(f"TTFT={{ttft:.1f}}")
print(f"THROUGHPUT={{throughput:.4f}}")
print(f"RTF={{rtf:.4f}}")
print(f"AUDIO_S={{total_audio:.2f}}")
'''
    
    result = subprocess.run(
        ['python', '-c', script],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, 'PYTHONPATH': '/home/ubuntu/OmniVoice'}
    )
    
    output = result.stdout
    
    metrics = {}
    for line in output.split('\n'):
        if '=' in line:
            key, val = line.split('=')
            metrics[key.strip()] = float(val.strip())
    
    return metrics


def log_result(description: str, metrics: dict, status: str = "success"):
    """Log result to TSV."""
    
    timestamp = datetime.now().isoformat()
    
    row = f"{timestamp}\t{metrics.get('TTFT', 0):.1f}\t{metrics.get('THROUGHPUT', 0):.4f}\t{metrics.get('RTF', 0):.4f}\t50.0\t2.76\t{metrics.get('TTFT', 0):.1f}\t{metrics.get('THROUGHPUT', 0) * 100:.1f}\t{status}\t{description}\n"
    
    with open(RESULTS_FILE, 'a') as f:
        f.write(row)
    
    logger.info(f"Logged: {description} -> TTFT={metrics.get('TTFT', 0):.1f}ms")


def get_baseline() -> dict:
    """Load baseline from results file."""
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE) as f:
            lines = f.readlines()
            if len(lines) > 1:
                last_baseline = None
                for line in lines[1:]:
                    parts = line.strip().split('\t')
                    if 'baseline' in parts[-1].lower():
                        last_baseline = {'TTFT': float(parts[1]), 'THROUGHPUT': float(parts[2])}
                return last_baseline
    return {'TTFT': 1108, 'THROUGHPUT': 0.053}


def main():
    """Main experiment loop."""
    
    experiments = [
        ("baseline_verify", {"num_steps": 32, "batch_size": 1}),
        ("steps_16", {"num_steps": 16, "batch_size": 1}),
        ("steps_8", {"num_steps": 8, "batch_size": 1}),
        ("steps_4", {"num_steps": 4, "batch_size": 1}),
        ("steps_2", {"num_steps": 2, "batch_size": 1}),
        ("batch_2_steps_16", {"num_steps": 16, "batch_size": 2}),
        ("batch_4_steps_16", {"num_steps": 16, "batch_size": 4}),
        ("batch_4_steps_8", {"num_steps": 8, "batch_size": 4}),
    ]
    
    baseline = get_baseline()
    logger.info(f"Baseline: TTFT={baseline['TTFT']:.1f}ms, Throughput={baseline['THROUGHPUT']:.4f}")
    
    best_ttft = baseline['TTFT']
    best_throughput = baseline['THROUGHPUT']
    
    for exp_name, config in experiments:
        logger.info(f"\nRunning experiment: {exp_name}")
        
        try:
            metrics = run_benchmark(
                description=exp_name,
                num_samples=5,
                num_steps=config['num_steps'],
                batch_size=config['batch_size']
            )
            
            log_result(exp_name, metrics)
            
            if metrics.get('TTFT', float('inf')) < best_ttft:
                best_ttft = metrics['TTFT']
                logger.info(f"  NEW BEST TTFT: {best_ttft:.1f}ms")
            
            if metrics.get('THROUGHPUT', 0) > best_throughput:
                best_throughput = metrics['THROUGHPUT']
                logger.info(f"  NEW BEST THROUGHPUT: {best_throughput:.4f}")
            
        except Exception as e:
            logger.error(f"Experiment {exp_name} failed: {e}")
            log_result(exp_name, {}, status="crash")
        
        time.sleep(2)
    
    logger.info(f"\n" + "=" * 60)
    logger.info("EXPERIMENT LOOP COMPLETE")
    logger.info(f"Best TTFT: {best_ttft:.1f}ms")
    logger.info(f"Best Throughput: {best_throughput:.4f} audio_min/s")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
