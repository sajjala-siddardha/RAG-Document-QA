import streamlit as st
import tempfile
import os
import logging

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate

from transformers import pipeline

# -------------------------------------------------
# App Config
# -------------------------------------------------
st.set_page_config(page_title="Document Q&A (RAG)", layout="wide")
st.title("📄 Document Question Answering using RAG")
st.write("Upload any PDF or TXT file and ask questions based on its content.")

logging.basicConfig(level=logging.INFO)

# -------------------------------------------------
# Cache Embeddings
# -------------------------------------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

# -------------------------------------------------
# Cache LLM
# -------------------------------------------------
@st.cache_resource
def load_llm():
    hf_pipeline = pipeline(
        "text-generation",   # Compatible with current transformers
        model="google/flan-t5-small",
        max_new_tokens=200,
        temperature=0.0,
        do_sample=False
    )
    return HuggingFacePipeline(pipeline=hf_pipeline)

# -------------------------------------------------
# Build Vector Store
# -------------------------------------------------
def build_vectorstore(file_path):
    if file_path.lower().endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    elif file_path.lower().endswith(".txt"):
        loader = TextLoader(file_path)
    else:
        raise ValueError("Unsupported file type. Please upload PDF or TXT.")

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=80
    )
    chunks = splitter.split_documents(documents)

    embeddings = load_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore

# -------------------------------------------------
# File Upload
# -------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload a document",
    type=["pdf", "txt"]
)

if uploaded_file:
    with st.spinner("Processing document..."):
        suffix = os.path.splitext(uploaded_file.name)[1]

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.read())
            temp_path = tmp_file.name

        vectorstore = build_vectorstore(temp_path)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
        llm = load_llm()

        st.success("Document processed successfully!")

    # -------------------------------------------------
    # Question Input
    # -------------------------------------------------
    question = st.text_input("Ask a question about the document")

    if question:
        docs = retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in docs)

        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""
You are a helpful assistant answering questions based on a document.

Use ONLY the information provided in the context below.
Give a clear and concise answer.
If the answer is not found in the context, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""
        )

        final_prompt = prompt.format(
            context=context,
            question=question
        )

        answer = llm.invoke(final_prompt)

        st.subheader("Answer")
        st.write(answer)

        with st.expander("Retrieved Context"):
            st.write(context)

    os.remove(temp_path)
