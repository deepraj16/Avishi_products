import streamlit as st
import json
import os
from langchain_mistralai.chat_models import ChatMistralAI
from langchain_mistralai.embeddings import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
from langchain.docstore.document import Document
from pathlib import Path

from chain import create_conversational_chain
from load_data import load_data
from tra import translate_english_to_hindi, translate_hindi_to_english, detect_language
from llm import initialize_llm

os.environ["MISTRAL_API_KEY"] = "lHcwga2vJ6yyjV470WdMIFn5hRgtMbcc"


st.set_page_config(
    page_title="Avishi Chat",
    page_icon="🐮",
    layout="centered"
)

st.markdown("""
    <style>
    .main {background-color: #fafafa;}
    .stChatMessage {border-radius: 8px;}
    h1 {text-align: center; color: #2E7D32; font-size: 1.8rem;}
    </style>
""", unsafe_allow_html=True)


def main():
    st.title("Avishi Chat(Ask in Hindi OR English ) 🐮🐔🐷")
    
    if 'vectorstore' not in st.session_state:
        with st.spinner("⚡ Loading ..."):
            try:
                vectorstore, products, faqs = load_data()
                st.session_state.vectorstore = vectorstore
                st.session_state.products = products
                st.session_state.faqs = faqs
                st.session_state.llm = initialize_llm()
                st.session_state.chain = create_conversational_chain(
                    st.session_state.vectorstore, 
                    st.session_state.llm
                )
                st.session_state.messages = [
                    {"role": "assistant", "content": "Hi! Ask me about Avishi products for your animals."}
                ]
            except FileNotFoundError:
                st.error("Missing 'products.json' or 'faq.json'")
                st.stop()
            except json.JSONDecodeError:
                st.error("Invalid JSON format")
                st.stop()
    
    # Display chat
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask me..."):
        # Detect input language
        input_lang = detect_language(prompt)
        original_prompt = prompt
        
        # Translate to English if Hindi (for processing)
        if input_lang == "hi":
            prompt = translate_hindi_to_english(prompt)
            display_prompt = original_prompt  # Show original Hindi
        else:
            display_prompt = prompt
        
        # Add user message (show in original language)
        st.session_state.messages.append({"role": "user", "content": display_prompt})
        with st.chat_message("user"):
            st.markdown(display_prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            message_placeholder.markdown("💭")
            
            # Get response (in English)
            result = st.session_state.chain({"question": prompt})
            response = result['answer']
            
            # ALWAYS translate response to Hindi
            hindi_response = translate_english_to_hindi(response)
            
            # Display in Hindi
            message_placeholder.markdown(hindi_response)
        
        # Add assistant message (always in Hindi)
        st.session_state.messages.append({
            "role": "assistant", 
            "content": hindi_response
        })
    
    with st.sidebar:
        st.subheader("⚡ Quick Ask")
        
        quick_questions = [
            ("🐮 Dairy cows", "What's good for dairy cows?"),
            ("🐔 Broiler", "How to improve broiler growth?"),
            ("🥚 Egg quality", "Better egg quality?"),
            ("🤰 Pre-calving", "What before calving?"),
            ("💪 Immunity", "Immunity product?"),
            ("🦴 Bones", "Bone strength?")
        ]
        
        for label, question in quick_questions:
            if st.button(label, key=label, use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": question})
                
                # Get response in English
                result = st.session_state.chain({"question": question})
                response = result['answer']
                
                # ALWAYS translate to Hindi
                hindi_response = translate_english_to_hindi(response)
                
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": hindi_response
                })
                st.rerun()
        
        # Clear chat button
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = [
                {"role": "assistant", "content": "Hi! Ask me about Avishi products for your animals."}
            ]
            st.session_state.chain.memory.clear()
            st.rerun()

if __name__ == "__main__":
    main()