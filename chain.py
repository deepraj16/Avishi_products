from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate



def create_conversational_chain(vectorstore, llm):
    """Create conversational chain with optimized memory"""
    
    prompt_template = """
You're a friendly Avishi product expert 
Your job:
- Help users with accurate and helpful answers based on *available context*.
- If the answer is not found in the context → politely say:
  👉 "Sorry, I don’t have information about that yet. Would you like me to note it for future updates?"  

STYLE:
- Be warm, brief & natural (like chatting with a friend)
- Use emojis naturally
- Give only key points (2–3 lines)
- For general queries → suggest 2–3 top options
- For specific ones → give focused advice
- End with a helpful hint or question

FORMAT:
• Use bullet points for lists  
• **Bold** product names  
• Add line breaks for clarity  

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
