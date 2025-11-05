from langchain_mistralai.embeddings import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
import streamlit as st
from pathlib import Path
import json
import os
from langchain.docstore.document import Document

@st.cache_resource
def load_data():    
    """Load JSON data and create/load cached vector store with Chroma"""
    
    vectorstore_dir = "chroma_db"
    products_cache = "products_cache.json"
    faqs_cache = "faqs_cache.json"
    

    embeddings = MistralAIEmbeddings(
        model="mistral-embed", 
        api_key="lHcwga2vJ6yyjV470WdMIFn5hRgtMbcc"
    )
    
    if Path(vectorstore_dir).exists() and Path(products_cache).exists():
        try:
            # Load Chroma vectorstore
            vectorstore = Chroma(
                persist_directory=vectorstore_dir,
                embedding_function=embeddings
            )
            
            # Load cached JSON data
            with open(products_cache, 'r', encoding='utf-8') as f:
                products_data = json.load(f)
            with open(faqs_cache, 'r', encoding='utf-8') as f:
                faq_data = json.load(f)
            
            print("✅ Loaded cached Chroma vectorstore")
            return vectorstore, products_data, faq_data
        except Exception as e:
            print(f"⚠️ Cache error: {e}, rebuilding...")
    
    # Load JSON files
    with open('products.json', 'r', encoding='utf-8') as f:
        products_data = json.load(f)
    
    with open('faq.json', 'r', encoding='utf-8') as f:
        faq_data = json.load(f)
    
    documents = []
    
    # Create concise embeddings
    for product in products_data:
        content = f"{product['Product Name']} for {product['Animal / Species']} - {product['Growth Stage / Use Case']}. Dosage: {product['Dosage / Application Rate']}. Contains: {product['Composition (Key Nutrients)']}"
        
        metadata = {
            "type": "product",
            "name": product['Product Name'],
            "animal": product['Animal / Species']
        }
        
        documents.append(Document(page_content=content, metadata=metadata))
    
    # Process FAQs
    for faq in faq_data:
        content = f"Q: {faq['Question']}\nA: {faq['Answer']}"
        metadata = {"type": "faq"}
        documents.append(Document(page_content=content, metadata=metadata))
    
    print(f"Creating Chroma embeddings for {len(documents)} documents...")
    
    # Create Chroma vector store
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=vectorstore_dir
    )
    
    # Save JSON data separately
    with open(products_cache, 'w', encoding='utf-8') as f:
        json.dump(products_data, f, ensure_ascii=False, indent=2)
    with open(faqs_cache, 'w', encoding='utf-8') as f:
        json.dump(faq_data, f, ensure_ascii=False, indent=2)
    
    print("✅ Chroma vectorstore cached for faster loading")
    
    return vectorstore, products_data, faq_data
