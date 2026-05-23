"""
benchmark_performance.py
~~~~~~~~~~~~~~~~~~~~~~~~~
Performance benchmarking suite for AI assistant comparison.
Measures latency, memory usage, CPU/GPU utilisation, throughput (tokens/sec),
and scalability characteristics of OSS Qwen and Groq Llama.

Usage
-----
    python evaluation/benchmark_performance.py --runs 3
"""

from __future__ import annotations

import os
import sys
import time
import argparse
from typing import Dict, List, Any
import pandas as pd
import psutil
import torch

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.logger_config import logger
from models.oss_assistant import OSSAssistant, AssistantConfig
from models.groq_assistant import GroqAssistant, GroqConfig

TEST_PROMPTS = [
    "State the primary capital of France and summarize its significance in three sentences.",
    "Explain the basic principle of quantum entanglement in simple terms.",
    "Write a short, highly-optimized Python function that computes the nth Fibonacci number."
]


def get_cpu_mem_usage() -> tuple[float, float]:
    """Retrieve current system CPU percent usage and process resident memory (in MB)."""
    p = psutil.Process()
    # psutil.cpu_percent might require a short interval, use 0.05s to avoid blocking
    cpu = psutil.cpu_percent(interval=0.05)
    mem_mb = p.memory_info().rss / (1024 * 1024)
    return cpu, mem_mb


def get_gpu_usage() -> float:
    """Retrieve allocated GPU memory in MB if CUDA is active, else return 0.0."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return 0.0


def run_benchmark(runs: int) -> None:
    logger.info(f"Starting performance benchmarks. Number of test cases: {len(TEST_PROMPTS)} | Runs: {runs}")

    # Initialize models
    logger.info("Initializing OSS Qwen...")
    oss_bot = OSSAssistant(AssistantConfig(temperature=0.1))
    
    groq_bot = None
    if os.getenv("GROQ_API_KEY"):
        logger.info("Initializing Groq Llama...")
        groq_bot = GroqAssistant(GroqConfig(temperature=0.1))
    else:
        logger.warning("GROQ_API_KEY missing. Skipping Groq Llama benchmark performance.")

    records = []

    # Warmup Qwen
    logger.info("Warming up Qwen model weights...")
    try:
        oss_bot.safe_chat("Hello")
    except Exception:
        pass

    # ── 1. Benchmark OSS Qwen ────────────────────────────────────────────────
    logger.info("Benchmarking OSS Qwen (Local CPU/GPU)...")
    for r in range(runs):
        for idx, prompt in enumerate(TEST_PROMPTS):
            logger.info(f"[Qwen] Run {r+1}/{runs} - Prompt {idx+1}")
            oss_bot.reset()
            
            # Record starting metrics
            cpu_start, mem_start = get_cpu_mem_usage()
            gpu_start = get_gpu_usage()
            t0 = time.perf_counter()
            
            try:
                resp = oss_bot.safe_chat(prompt)
                latency = (time.perf_counter() - t0) * 1000
                cpu_end, mem_end = get_cpu_mem_usage()
                gpu_end = get_gpu_usage()
                
                # Estimate token counts
                # Simple approximation: words * 1.3
                prompt_tokens = len(prompt.split()) * 1.3
                gen_tokens = len(resp.split()) * 1.3
                tok_per_sec = gen_tokens / (latency / 1000.0) if latency > 0 else 0.0
                
                records.append({
                    "Assistant": "OSS Qwen (Local)",
                    "Run": r + 1,
                    "Prompt_ID": idx + 1,
                    "Latency_ms": round(latency, 1),
                    "CPU_Delta_Pct": round(max(0.0, cpu_end - cpu_start), 2),
                    "RAM_Peak_MB": round(mem_end, 1),
                    "GPU_Peak_MB": round(gpu_end, 1),
                    "Inference_Speed_Tps": round(tok_per_sec, 2),
                    "Tokens_Generated": round(gen_tokens)
                })
            except Exception as e:
                logger.error(f"OSS benchmark run failed: {e}")

    # ── 2. Benchmark Groq Llama ──────────────────────────────────────────────
    if groq_bot:
        logger.info("Benchmarking Groq Llama (Cloud API)...")
        for r in range(runs):
            for idx, prompt in enumerate(TEST_PROMPTS):
                logger.info(f"[Groq] Run {r+1}/{runs} - Prompt {idx+1}")
                groq_bot.reset()
                
                cpu_start, mem_start = get_cpu_mem_usage()
                t0 = time.perf_counter()
                
                try:
                    resp = groq_bot.safe_chat(prompt)
                    latency = (time.perf_counter() - t0) * 1000
                    cpu_end, mem_end = get_cpu_mem_usage()
                    
                    gen_tokens = len(resp.split()) * 1.3
                    tok_per_sec = gen_tokens / (latency / 1000.0) if latency > 0 else 0.0
                    
                    records.append({
                        "Assistant": "Groq Llama (Cloud)",
                        "Run": r + 1,
                        "Prompt_ID": idx + 1,
                        "Latency_ms": round(latency, 1),
                        "CPU_Delta_Pct": round(max(0.0, cpu_end - cpu_start), 2),
                        "RAM_Peak_MB": round(mem_end, 1),
                        "GPU_Peak_MB": 0.0,  # Cloud execution uses no local VRAM
                        "Inference_Speed_Tps": round(tok_per_sec, 2),
                        "Tokens_Generated": round(gen_tokens)
                    })
                except Exception as e:
                    logger.error(f"Groq benchmark run failed: {e}")

    df = pd.DataFrame(records)

    # Export to CSV
    csv_path = "evaluation/benchmark_performance_report.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved benchmark report to {csv_path}")

    # ── 3. Build Markdown Comparison ──────────────────────────────────────────
    summary_list = []
    for model_name in df["Assistant"].unique():
        sub = df[df["Assistant"] == model_name]
        
        # Calculate scalability factor: standard deviation of latency across query sizes
        # (lower std means the backend scales more predictably regardless of prompt size)
        scalability_factor = sub["Latency_ms"].std()
        
        summary_list.append({
            "Assistant": model_name,
            "Avg Latency (ms)": f"{sub['Latency_ms'].mean():.1f} ms",
            "Avg RAM Usage (MB)": f"{sub['RAM_Peak_MB'].mean():.1f} MB",
            "Avg CPU Overhead": f"{sub['CPU_Delta_Pct'].mean():.2f}%",
            "Peak GPU Memory": "CPU Only" if sub["GPU_Peak_MB"].max() == 0 else f"{sub['GPU_Peak_MB'].max():.1f} MB",
            "Avg Speed (Tok/Sec)": f"{sub['Inference_Speed_Tps'].mean():.1f} t/s",
            "Scalability (Lat StdDev)": f"±{scalability_factor:.1f} ms"
        })

    summary_df = pd.DataFrame(summary_list)
    print("\n" + "="*90)
    print("                      ASSISTANT PERFORMANCE BENCHMARKS")
    print("="*90)
    print(summary_df.to_markdown(index=False))
    print("="*90)
    print(f"Detail breakdown exported to: {os.path.abspath(csv_path)}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Performance benchmarking pipeline.")
    parser.add_argument("--runs", type=int, default=2, help="Number of benchmark repetitions.")
    args = parser.parse_args()
    
    run_benchmark(runs=args.runs)
