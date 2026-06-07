from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


st.set_page_config(page_title="PDF RAG Chatbot", page_icon=":page_facing_up:", layout="wide")


@st.cache_resource(show_spinner=False)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def save_uploaded_pdf(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        return Path(temp_file.name)


def load_pdf_documents(uploaded_files) -> list[Document]:
    documents: list[Document] = []

    for uploaded_file in uploaded_files:
        temp_path = save_uploaded_pdf(uploaded_file)
        try:
            loader = PyPDFLoader(str(temp_path))
            pages = loader.load()

            for page in pages:
                page.metadata["source"] = uploaded_file.name
                page.metadata["page"] = int(page.metadata.get("page", 0)) + 1
                documents.append(page)
        finally:
            temp_path.unlink(missing_ok=True)

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_documents(documents)


def build_vector_store(chunks: list[Document]) -> Chroma:
    return Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name="pdf_rag_chatbot",
    )


def format_context(documents: list[Document]) -> str:
    context_blocks = []

    for index, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "Unknown PDF")
        page = doc.metadata.get("page", "Unknown page")
        context_blocks.append(
            f"[Source {index}: {source}, page {page}]\n{doc.page_content}"
        )

    return "\n\n".join(context_blocks)


def answer_question(question: str, vector_store: Chroma, model_name: str) -> tuple[str, list[Document]]:
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    relevant_docs = retriever.invoke(question)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a careful PDF question-answering assistant.
Answer only from the provided context.
If the context does not contain the answer, say you could not find it in the uploaded PDFs.
Include short inline citations like [Source 1] when using facts from the context.
""".strip(),
            ),
            (
                "human",
                "Question: {question}\n\nContext:\n{context}",
            ),
        ]
    )

    llm = ChatOllama(model=model_name, temperature=0)
    chain = prompt | llm
    response = chain.invoke(
        {
            "question": question,
            "context": format_context(relevant_docs),
        }
    )

    return response.content, relevant_docs


def render_sources(documents: list[Document]) -> None:
    st.subheader("Citations")

    for index, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "Unknown PDF")
        page = doc.metadata.get("page", "Unknown page")

        with st.expander(f"Source {index}: {source}, page {page}"):
            st.write(doc.page_content[:1200])


st.title("PDF RAG Chatbot")
st.caption("Upload PDFs, ask questions, and get grounded answers with citations.")

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox(
        "Ollama model",
        ["llama3.2", "mistral", "qwen2.5"],
        index=0,
    )
    st.caption(f"Embeddings: `{EMBEDDING_MODEL}`")
    st.caption("Run `ollama serve` and pull your selected model before asking questions.")

uploaded_files = st.file_uploader(
    "Upload one or more PDFs",
    type=["pdf"],
    accept_multiple_files=True,
)

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

uploaded_names = [file.name for file in uploaded_files] if uploaded_files else []

if uploaded_files and uploaded_names != st.session_state.processed_files:
    with st.spinner("Reading PDFs and building the vector index..."):
        docs = load_pdf_documents(uploaded_files)
        chunks = split_documents(docs)

        if chunks:
            st.session_state.vector_store = build_vector_store(chunks)
            st.session_state.processed_files = uploaded_names
            st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} PDF(s).")
        else:
            st.session_state.vector_store = None
            st.warning("No extractable text was found in the uploaded PDFs.")

question = st.chat_input("Ask a question about the uploaded PDFs")

if question:
    if st.session_state.vector_store is None:
        st.warning("Upload at least one PDF before asking a question.")
    else:
        st.chat_message("user").write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the PDFs and asking Ollama..."):
                try:
                    answer, sources = answer_question(
                        question,
                        st.session_state.vector_store,
                        model_name,
                    )
                except Exception as exc:
                    st.error(
                        "Could not get an answer. Make sure Ollama is running and the selected model is installed."
                    )
                    st.code(str(exc))
                else:
                    st.write(answer)
                    render_sources(sources)
