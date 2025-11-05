from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate



def create_conversational_chain(vectorstore, llm):
    """Create conversational chain with optimized memory"""
    
    prompt_template = """You are an expert assistant for Avishi Biosciences products. Use the following context to answer the question comprehensively.

When answering:
1. If it's a product query, provide:
   - Product name
   - Suitable animal/species
   - Growth stage/use case
   - **Dosage/Application Rate** (be very specific)
   - **Composition (Key Nutrients)**

2. If it's a general question, provide clear and helpful information from the FAQs.

3. Be specific about dosages, frequencies, and durations.

4. If multiple products are relevant, list them with brief descriptions.

5. Always be practical and farmer-friendly in your language.

Chat history: {chat_history}
Context: {context}
Question: {question}

Your friendly response:
"""

    PROMPT = PromptTemplate(
        template=prompt_template, 
        input_variables=["chat_history", "context", "question"]
    )
    
    memory = ConversationBufferWindowMemory(
        k=3,
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )
    
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(
            search_kwargs={"k": 2}
        ),
        memory=memory,
        combine_docs_chain_kwargs={"prompt": PROMPT},
        return_source_documents=False,
        verbose=False
    )
    
    return chain
