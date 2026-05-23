# Hugging Face Spaces Deployment Guide

This guide walks you through deploying the CPU-optimized local Qwen assistant on Hugging Face Spaces using Streamlit.

---

## 1. Quick Setup on Hugging Face

1. Log in to [Hugging Face](https://huggingface.co/).
2. Click on your profile icon in the top right and select **New Space**.
3. Configure your Space:
   - **Space Name**: Select a unique name (e.g., `qwen-oss-assistant`).
   - **SDK**: Select **Streamlit**.
   - **Hardware**: Choose **CPU Basic (Free - 2 vCPU, 16GB RAM, 0.00 USD/hr)**.
   - **Visibility**: Set as **Public** or **Private** based on preference.
4. Click **Create Space**.

---

## 2. Deploying Files

Clone the generated Space git repository locally, copy the contents of the `deployment/` directory into it, and push, OR upload the files directly via the Hugging Face Spaces web interface:

1. Upload `app.py` as the main application file.
2. Upload `requirements.txt` to manage dependencies.

Once pushed, Hugging Face will automatically trigger a build, install dependencies, download the model, and run the Streamlit app.

---

## 3. RAM Optimization & CPU Inference Techniques

The deployment implements specific techniques to run efficiently on the free CPU-only node:

### A. Model Selection: Qwen2.5-0.5B-Instruct
- **Vast RAM Reduction**: Qwen2.5-0.5B requires only ~1 GB of storage and fits easily into system memory, avoiding out-of-memory (OOM) crashes on the 16 GB RAM limitation of basic Spaces.
- **Fast Startup**: Small weight footprint reduces model download and loading latency down to under 15-20 seconds.

### B. Memory-Efficient Hugging Face Loading (`low_cpu_mem_usage=True`)
- Standard loading duplicates weight structures in memory temporarily. Using `low_cpu_mem_usage=True` forces PyTorch to load weights sequentially, lowering the peak memory ceiling at startup.

### C. Device Mapping and Precision Calibration
- Explicity forces `device_map="cpu"` and `torch_dtype=torch.float32`. Float32 is native to CPU registers, yielding cleaner instruction pathways compared to floating point emulation of half-precision (float16) on standard CPU cores.

### D. Cached Resources (`@st.cache_resource`)
- Streamlit's resource cashing decorator ensures that the weights are loaded into RAM once and reused across user sessions, preventing duplicate loads from crashing the container.

### E. Real-time Streaming (`TextIteratorStreamer`)
- Streaming outputs chunk-by-chunk using a background thread improves perceived response speed, bypassing blockages and timeout limits.
