
from langchain_mistralai import ChatMistralAI
import streamlit as st
@st.cache_resource
def initialize_llm():
    """Initialize LLM with optimized settings"""
    return ChatMistralAI(
        model="open-mistral-7b",
        api_key="lHcwga2vJ6yyjV470WdMIFn5hRgtMbcc",
        temperature=0.2,
        max_tokens=200
    )
