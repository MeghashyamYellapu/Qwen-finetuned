# app.py
import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load your model
MODEL_NAME = "MeghashyamYellapu/qwen-final"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    return tokenizer, model

st.title("Qwen Model Playground 🚀")
st.write("Running your model: **MeghashyamYellapu/qwen-final**")

tokenizer, model = load_model()

# User input
prompt = st.text_area("Enter your prompt:", "Hello, how are you?")

if st.button("Generate"):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    st.subheader("Model Response:")
    st.write(response)
