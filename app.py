"""
app.py
Streamlit interface for the Multi-Document Research Assistant.
- Upload PDFs
- Build FAISS vector DB
- Ask research questions with conversation memory
"""

import os
import streamlit as st
from dotenv import load_dotenv

from rag_utils import load_pdfs, split_documents, build_vector_db
from chat_engine import load_vector_db, ask_question
from langchain_classic.memory import ConversationBufferMemory

# Load environment variables
load_dotenv()

# Ensure upload directory exists
os.makedirs("uploads", exist_ok=True)

# Streamlit page settings
st.set_page_config(page_title="📚 Multi-Document Research Assistant", layout="wide")

# 🧠 Initialize memory once
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history",
        input_key="question"
    )

# 🧱 Initialize vector DB state
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

# Sidebar for PDF uploads
st.sidebar.header("📂 Upload Research Documents")
uploaded_files = st.sidebar.file_uploader(
    "Upload one or more PDF files", type=["pdf"], accept_multiple_files=True
)

if uploaded_files:
    st.sidebar.success(f"{len(uploaded_files)} file(s) uploaded")

    # Save and process PDFs
    all_docs = []
    for uploaded_file in uploaded_files:
        file_path = os.path.join("uploads", uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.read())

        pdf_text = load_pdfs([file_path])
        docs = split_documents(pdf_text)
        all_docs.extend(docs)

    # Build FAISS DB only once
    with st.spinner("Building knowledge base..."):
        vector_db = build_vector_db(all_docs)
        st.session_state.vector_db = vector_db
        vector_db.save_local("faiss_index")

    st.sidebar.success("✅ Knowledge base created and saved!")
else:
    st.sidebar.info("👈 Upload PDFs to begin.")

# Main chat interface
st.title("🧠 Multi-Document Research Assistant")

# Load FAISS index if available
if st.session_state.vector_db is None and os.path.exists("faiss_index"):
    st.session_state.vector_db = load_vector_db("faiss_index")

# Ensure DB is ready before accepting queries
if st.session_state.vector_db:
    query = st.text_input("Ask a question about your documents:")

    if st.button("Generate Answer") and query.strip():
        with st.spinner("Analyzing your documents..."):
            answer, sources = ask_question(st.session_state.vector_db, query, st.session_state.memory)

        st.subheader("💡 Answer")
        st.write(answer)

        if sources:
            st.subheader("📎 Sources")
            for src in sources:
                page = src.get("page", "N/A")
                name = src.get("source", "Unknown document")
                st.markdown(f"- **{name}** (Page {page})")

        # Optional: Display chat history
        st.subheader("🗣️ Conversation History")
        chat_history = st.session_state.memory.load_memory_variables({}).get("chat_history", "")
        if chat_history:
            st.text(chat_history)

else:
    st.info("Please upload PDFs in the sidebar to build your knowledge base.")
