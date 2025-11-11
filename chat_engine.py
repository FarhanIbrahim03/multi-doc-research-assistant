"""
chat_engine.py
Implements the Retrieval-Augmented Generation (RAG) logic:
- Loads FAISS index
- Retrieves context chunks
- Queries the LLM with retrieved information
"""

import os
from typing import List, Tuple
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
from langchain_classic.memory import ConversationBufferMemory

from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def load_vector_db(index_path: str = "faiss_index"):
    """
     Load FAISS index from disk.
    """
    embeddings = SentenceTransformerEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    return vector_db


def ask_question(vector_db: FAISS, query: str, memory,  top_k: int = 4) -> Tuple[str, List[dict]]:
    """
     Retrieve relevant chunks and generate an answer.
     Returns: (answer_text, source_metadata)
    """
    # Step 1: Retrieve top-k relevant chunks
    docs = vector_db.similarity_search(query, k=top_k)

    context = "\n\n".join([d.page_content for d in docs])

    # Step 2: Create prompt template
    history = memory.load_memory_variables({}).get("chat_history", "")
    template =  f"""
You are an intelligent research assistant.

Here is the conversation so far:
{history}

Use the following context to answer the new question.
If the answer cannot be found in the context, say "I don't know based on the provided documents."

Context:
{context}

Question:
{{question}}

Answer:
"""

    prompt = PromptTemplate(template=template, input_variables=["context", "question"])

    # Step 3: Initialize LLM
    api_key = os.getenv("GOOGLE_API_KEY")
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3, google_api_key=api_key)

    # Step 4: Run chain
    chain = LLMChain(prompt=prompt, llm=llm, memory=memory)
    answer = chain.run(context=context, question=query)

    # Step 5: Save memory for next turn
    memory.save_context({"question": query}, {"answer": answer})

    # Step 6: Collect metadata (sources)
    sources = [{"source": d.metadata.get("source", ""), "page": d.metadata.get("page", None)} for d in docs]

    return answer, sources
