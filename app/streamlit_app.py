"""Streamlit customer-support chatbot UI backed by a vLLM OpenAI-compatible API."""
import json
import os
from pathlib import Path

from openai import OpenAI
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
GEN_CFG_PATH = ROOT_DIR / "configs" / "generation.json"


def load_gen_defaults() -> dict:
    if GEN_CFG_PATH.exists():
        with GEN_CFG_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "system_prompt": "You are a helpful e-commerce customer support assistant.",
        "max_new_tokens": 384,
    }


def stream_reply(client: OpenAI, model: str, messages: list[dict], temperature: float, max_tokens: int):
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def main() -> None:
    defaults = load_gen_defaults()
    st.set_page_config(page_title="E-Commerce Support Chatbot", page_icon="🛍️", layout="centered")
    st.title("🛍️ Customer Support Chatbot")
    st.caption("Powered by fine-tuned Qwen2.5-1.5B-Instruct served with vLLM")

    with st.sidebar:
        st.header("API & Generation Settings")
        base_url = st.text_input(
            "vLLM Base URL",
            value=os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
        )
        model_name = st.text_input(
            "Served Model Name",
            value=os.getenv("VLLM_MODEL", "support-bot"),
        )
        api_key = os.getenv("VLLM_API_KEY", "not-needed") or "not-needed"
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.05)
        max_tokens = st.slider(
            "Max New Tokens",
            min_value=64,
            max_value=512,
            value=int(defaults.get("max_new_tokens", 384)),
            step=32,
        )

        st.divider()
        st.subheader("Quick Demo Prompts")
        demo_prompts = [
            "question about cancelling order {{Order Number}}",
            "do you ship to {{Delivery City}}?",
            "I need help recovering my account password",
            "what is your refund policy?",
        ]
        selected_demo = None
        for idx, p in enumerate(demo_prompts):
            if st.button(p, key=f"demo_{idx}", use_container_width=True):
                selected_demo = p

        if st.button("Clear Chat", type="secondary", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask about orders, refunds, shipping, or account...")
    prompt = selected_demo or user_input

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        api_messages = [{"role": "system", "content": defaults["system_prompt"]}] + st.session_state.messages
        client = OpenAI(base_url=base_url, api_key=api_key)

        with st.chat_message("assistant"):
            try:
                reply = st.write_stream(
                    stream_reply(client, model_name, api_messages, temperature, max_tokens)
                )
                st.session_state.messages.append({"role": "assistant", "content": reply})
            except Exception as exc:
                st.error(f"Could not reach vLLM server at {base_url}: {exc}")


if __name__ == "__main__":
    main()
