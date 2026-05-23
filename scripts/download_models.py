"""
Download and cache Hugging Face models locally.
Run once before starting the app: python scripts/download_models.py
"""

import os
from dotenv import load_dotenv

load_dotenv()

# Use the path from .env or default to D:/hf_cache
HF_CACHE = os.getenv("HF_HOME", "D:/hf_cache")
os.environ["HF_HOME"] = HF_CACHE
os.environ["TRANSFORMERS_CACHE"] = os.path.join(HF_CACHE, "hub")

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODELS = [
    # Lightweight — good for CPU
    ("google/flan-t5-large", AutoModelForSeq2SeqLM),
    # Uncomment for heavier models (requires 16 GB+ RAM or GPU):
    # ("mistralai/Mistral-7B-Instruct-v0.2", AutoModelForCausalLM),
]

def download_all():
    for model_id, model_cls in MODELS:
        print(f"\n⬇  Downloading: {model_id}")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = model_cls.from_pretrained(model_id, torch_dtype="auto")
            print(f"✅  Cached: {model_id}")
            del model, tokenizer  # free memory after caching
        except Exception as e:
            print(f"❌  Failed {model_id}: {e}")

if __name__ == "__main__":
    print(f"Cache directory: {HF_CACHE}")
    download_all()
    print("\n🎉 All models downloaded successfully.")
