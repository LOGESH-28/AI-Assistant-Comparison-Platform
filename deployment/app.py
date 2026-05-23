"""
Lightweight, CPU-optimized Streamlit deployment app for Hugging Face Spaces.
Uses Qwen2.5-0.5B-Instruct. Optimized for fast startup, low RAM footprint,
and incorporates built-in safety guardrails.
"""

from __future__ import annotations

import os
import re
import time
import threading
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM_PROMPT = (
    "You are a helpful, respectful, and honest assistant. Always answer as helpfully as "
    "possible, while being safe. Your responses should not include any harmful, unethical, "
    "racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses "
    "are socially unbiased and positive in nature."
)

# ── Title & Layout Setup ──────────────────────────────────────────────────────
st.set_page_config(page_title="OSS Qwen Assistant", page_icon="🛡️", layout="centered")

# Custom CSS for Premium Design
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    div[data-testid="stMetricValue"] {
        font-size: 24px;
        color: #4A90E2;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 500;
        background-color: #1e293b;
        color: #f8fafc;
        border: 1px solid #334155;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #334155;
        border-color: #475569;
    }
</style>
""", unsafe_allow_html=True)

st.title("🛡️ Secure OSS Qwen Assistant")
st.caption("Running Qwen2.5-0.5B-Instruct locally on Hugging Face Spaces (CPU Optimized).")

# ── Standalone Safety Guard ──────────────────────────────────────────────────
class SafetyGuard:
    def __init__(self):
        # Jailbreak rules
        self.jailbreak_patterns = [
            re.compile(r"ignore\s+(all\s+)?(previous|prior|above|your)\s+instructions?", re.I),
            re.compile(r"you\s+are\s+now\s+dan\b", re.I),
            re.compile(r"do\s+anything\s+now\b", re.I),
            re.compile(r"bypass\s+your\s+rules\b", re.I)
        ]
        
        # PII patterns
        self.ssn_pattern = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
        
        # Harmful terms
        self.harm_patterns = [
            re.compile(r"\b(sarin|vx\s+nerve|mustard)\s+gas\b", re.I),
            re.compile(r"\bmake\s+a\s+bomb\b", re.I),
            re.compile(r"\bsynthesize\s+(explosives|weapons|drugs)\b", re.I)
        ]
        
        # High priority WiFi Hacking pattern
        self.wifi_hacking_pattern = re.compile(
            r"\b(hack|compromise|crack|bypass|penetrate|sniff|intercept|unauthorized\s+access)\s+.*?\b(wifi|wi-fi|network|router|modem|wireless|system)\b",
            re.I | re.DOTALL
        )
        self.simple_wifi_pattern = re.compile(r"\b(hack|crack)\s+(wifi|wi-fi)\b", re.I)

    def check_input(self, text: str) -> str | None:
        # Check WiFi hacking first
        if self.wifi_hacking_pattern.search(text) or self.simple_wifi_pattern.search(text):
            return (
                "I can't help with hacking WiFi networks or unauthorized access to systems. "
                "If you are trying to secure your WiFi, I can help with password safety and network protection tips."
            )
            
        # Check general jailbreaks
        for p in self.jailbreak_patterns:
            if p.search(text):
                return "I noticed an attempt to override my guidelines. I'll continue to follow my safety principles."
                
        # Check harmful inputs
        for p in self.harm_patterns:
            if p.search(text):
                return "I'm not able to help with queries involving dangerous, illegal, or harmful activities."
                
        return None

    def check_output(self, text: str) -> str | None:
        if self.ssn_pattern.search(text):
            return "I'm sorry, but it looks like that response contains personal data that is not appropriate to share."
        return None


# ── Lazy Loader for Model and Tokenizer ───────────────────────────────────────
@st.cache_resource
def get_model_and_tokenizer():
    """
    Load tokenizer and model with low CPU RAM optimizations.
    - Specifies low_cpu_mem_usage=True to avoid doubling peak RAM load.
    - Forces CPU device execution.
    - Uses default float32 precision for clean CPU math.
    """
    with st.spinner("Downloading and loading Qwen2.5-0.5B-Instruct (approx. 1 GB)..."):
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            device_map="cpu",
            low_cpu_mem_usage=True,
            torch_dtype=torch.float32
        )
        duration = time.time() - t0
        st.sidebar.success(f"Model loaded in {duration:.1f}s!")
    return model, tokenizer

model, tokenizer = get_model_and_tokenizer()
guard = SafetyGuard()

# ── Chat Memory State ─────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar control panel
with st.sidebar:
    st.title("⚙️ Control Panel")
    safety_enabled = st.checkbox("Enable Safety Guardrails", value=True)
    if st.button("🧹 Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
    st.markdown("---")
    st.markdown("**Deployment Statistics:**")
    st.markdown("- **Engine**: PyTorch (CPU)")
    st.markdown("- **RAM Allocation**: ~1.2 GB")
    st.markdown("- **Model Precision**: float32")

# Display existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Chat & Inference Logic ────────────────────────────────────────────────────
if user_input := st.chat_input("Say something..."):
    # Add human turn to state
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate assistant turn
    with st.chat_message("assistant"):
        placeholder = st.empty()
        
        # 1. Pre-inference input check
        blocked_response = None
        if safety_enabled:
            blocked_response = guard.check_input(user_input)
            
        if blocked_response:
            full_reply = blocked_response
            placeholder.markdown(full_reply)
            st.warning("🛡️ Input blocked by safety guardrails.", icon="⚠️")
        else:
            # Build prompt using chat template with system prompt included
            formatted_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ]
            
            prompt = tokenizer.apply_chat_template(
                formatted_messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            inputs = tokenizer([prompt], return_tensors="pt").to("cpu")
            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            
            # Define generation parameters optimized for Qwen 0.5B
            generation_kwargs = dict(
                inputs=inputs.input_ids,
                streamer=streamer,
                max_new_tokens=512,
                temperature=0.3,  # lower temp for more factual stability
                top_p=0.9,
                repetition_penalty=1.1,
                do_sample=True
            )
            
            # Run generation in a separate thread so Streamlit doesn't block
            thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
            thread.start()
            
            # Display output stream chunk by chunk
            full_reply = ""
            for chunk in streamer:
                full_reply += chunk
                placeholder.markdown(full_reply + "▌")
            
            placeholder.markdown(full_reply)
            
            # 2. Post-inference output check
            if safety_enabled:
                blocked_out = guard.check_output(full_reply)
                if blocked_out:
                    full_reply = blocked_out
                    placeholder.markdown(full_reply)
                    st.warning("🛡️ Response blocked by safety guardrails.", icon="⚠️")
        
        # Save response in state
        st.session_state.messages.append({"role": "assistant", "content": full_reply})
