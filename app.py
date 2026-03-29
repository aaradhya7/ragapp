import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# -------------------------------
# 📄 Load PDF
# -------------------------------
loader = PyPDFLoader("gsoc.pdf")   # 👈 apna PDF yaha daal
docs = loader.load()

# -------------------------------
# ✂️ Split into chunks
# -------------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(docs)

# -------------------------------
# 🧠 Embeddings (FREE)
# -------------------------------
embeddings = HuggingFaceEmbeddings()

# -------------------------------
# 📦 Store in FAISS
# -------------------------------
db = FAISS.from_documents(chunks, embeddings)

# -------------------------------
# 🔍 Retriever
# -------------------------------
retriever = db.as_retriever()

# -------------------------------
# 🎨 UI
# -------------------------------
st.set_page_config(page_title="RAG Chatbot")
st.title("🤖 RAG Chatbot (No API)")

query = st.text_input("Ask a question:")

# -------------------------------
# 🧠 RAG Logic (NO LLM)
# -------------------------------
if query:
    docs = retriever.invoke(query)

    if docs:
        st.write("🤖 Answer (from document):")

        for i, doc in enumerate(docs[:3]):
            st.write(f"👉 {doc.page_content}")
    else:
        st.write("❌ No relevant information found.")