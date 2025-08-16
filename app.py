import os
import time
import threading
from typing import List, Dict, Any

import streamlit as st
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TextIteratorStreamer
)

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="LLM Finetuned Model Playground",
    page_icon="🤖",
    layout="wide"
)

st.markdown(
    """
    <style>
    .small-muted { color: #888; font-size: 0.85rem; }
    </style>
    """, unsafe_allow_html=True
)

# -----------------------------
# Utilities
# -----------------------------
def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def pick_dtype(device: str):
    # Conservative, broadly compatible defaults
    if device == "cuda":
        # bfloat16 is safe on Ampere+/A100/H100; float16 otherwise
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        # MPS prefers float16 for speed
        return torch.float16
    return torch.float32  # CPU

def chat_template(tokenizer, messages: List[Dict[str, str]]) -> str:
    """
    Use the model's built-in chat template if available (Qwen etc.).
    """
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    # Fallback: extremely basic prompt joiner
    sys = ""
    rest = []
    for m in messages:
        if m["role"] == "system":
            sys += m["content"] + "\n"
        elif m["role"] == "user":
            rest.append(f"User: {m['content']}")
        elif m["role"] == "assistant":
            rest.append(f"Assistant: {m['content']}")
    text = (sys + "\n".join(rest) + "\nAssistant:").strip()
    return text

@st.cache_resource(show_spinner="Loading tokenizer & model…")
def load_model_and_tokenizer(repo_or_path: str, device: str, dtype):
    """
    Loads tokenizer and model from a Hub repo id or local path.
    - For private repos, set env var HUGGINGFACEHUB_API_TOKEN.
    - Uses accelerate device_map='auto' for best placement.
    """
    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN", None)

    tokenizer = AutoTokenizer.from_pretrained(
        repo_or_path,
        trust_remote_code=True,
        token=hf_token
    )

    # If pad_token_id missing, set to eos to avoid warnings
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        repo_or_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map="auto",           # Let accelerate shard across GPUs/CPU if needed
        token=hf_token
    )

    # Some configs lack pad_token_id; keep things tidy
    if getattr(model.config, "pad_token_id", None) is None and getattr(model.config, "eos_token_id", None) is not None:
        model.config.pad_token_id = model.config.eos_token_id

    return tokenizer, model

def stream_generate(model, tokenizer, messages: List[Dict[str, str]], gen_kwargs: Dict[str, Any]):
    """
    Streams text chunks using TextIteratorStreamer in a background thread.
    Yields strings as they arrive.
    """
    text = chat_template(tokenizer, messages)
    inputs = tokenizer([text], return_tensors="pt")
    # Move tensors to first device of model (accelerate can place across devices)
    first_device = next(iter(model.hf_device_map or {"": model.device}))
    # If using device_map='auto', sending tensors to the first module’s device is usually fine:
    device_for_inputs = model.device if isinstance(first_device, torch.device) else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = {k: v.to(device_for_inputs) for k, v in inputs.items()}

    streamer = TextIteratorStreamer(
        tokenizer=tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )

    # Default IDs
    eos_id = model.config.eos_token_id
    pad_id = model.config.pad_token_id if model.config.pad_token_id is not None else eos_id

    generation_kwargs = dict(
        **inputs,
        streamer=streamer,
        eos_token_id=eos_id,
        pad_token_id=pad_id
    )
    generation_kwargs.update(gen_kwargs)

    # Background generation
    thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    # Stream out chunks
    for new_text in streamer:
        yield new_text

    thread.join()

# -----------------------------
# Sidebar: model & settings
# -----------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    st.markdown("**Model source**")
    mode = st.radio(
        "Load from",
        options=["HF Hub repo", "Local checkpoint"],
        index=0,
        label_visibility="collapsed"
    )

    default_repo = "Meghashyamyellapu/qwen-final"  # e.g., "Qwen/Qwen2.5-7B-Instruct"
    default_local = "/qwen-final"     # e.g., "/models/qwen2.5b-finetuned/checkpoint-2550"

    repo_or_path = st.text_input(
        "Repo id or local path",
        value=(default_repo if mode == "HF Hub repo" else default_local)
    )

    device = pick_device()
    dtype = pick_dtype(device)
    st.caption(f"Detected device: `{device}` | dtype: `{str(dtype).split('.')[-1]}`")

    with st.expander("Generation parameters", expanded=True):
        temperature = st.slider("temperature", 0.0, 2.0, 0.7, 0.05)
        top_p       = st.slider("top_p",       0.1, 1.0, 0.9, 0.05)
        top_k       = st.slider("top_k",       0,   100, 50, 1)
        max_new     = st.slider("max_new_tokens", 8, 4096, 512, 8)
        do_sample   = st.toggle("do_sample", value=True)
        rep_penalty = st.slider("repetition_penalty", 1.0, 2.0, 1.05, 0.01)

    system_prompt = st.text_area(
        "System prompt",
        value="You are Atomte_Ai chatbot, created by Atomte. You are a helpful assistant.",
        height=80
    )

    col1, col2 = st.columns(2)
    with col1:
        clear_model = st.button("🔁 Reload model (clear cache)")
    with col2:
        clear_chat = st.button("🧹 Clear chat")

    st.markdown(
        """
        <div class="small-muted">
        For private Hub repos, set <code>HUGGINGFACEHUB_API_TOKEN</code> in your environment.
        </div>
        """,
        unsafe_allow_html=True
    )

if clear_model:
    load_model_and_tokenizer.clear()

if "messages" not in st.session_state or clear_chat:
    st.session_state.messages = [{"role": "system", "content": system_prompt}]
else:
    # Keep the latest system message up-to-date
    if st.session_state.messages and st.session_state.messages[0]["role"] == "system":
        st.session_state.messages[0]["content"] = system_prompt
    else:
        st.session_state.messages.insert(0, {"role": "system", "content": system_prompt})

# -----------------------------
# Main chat UI
# -----------------------------
st.title("🤖 LLM chat playground")

# Display history (skip system message)
for m in st.session_state.messages:
    if m["role"] == "system":
        continue
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

user_input = st.chat_input("Type your message…")

if user_input:
    # Append user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Prepare assistant placeholder
    assistant_box = st.chat_message("assistant")
    stream_area = assistant_box.empty()

    # Load (or reuse cached) model/tokenizer
    tokenizer, model = load_model_and_tokenizer(repo_or_path, device, dtype)

    # Build messages for this turn
    convo = st.session_state.messages

    gen_kwargs = {
        "max_new_tokens": int(max_new),
        "do_sample": bool(do_sample),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "repetition_penalty": float(rep_penalty)
    }

    # Stream tokens
    partial = ""
    for chunk in stream_generate(model, tokenizer, convo, gen_kwargs):
        partial += chunk
        stream_area.markdown(partial)

    # Finalize turn
    st.session_state.messages.append({"role": "assistant", "content": partial})
