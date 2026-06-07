# 📄 PDF RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows users to upload PDF documents and ask questions about their content. The application uses semantic search to retrieve relevant document sections and a local Large Language Model (LLM) to generate accurate, context-aware answers with source citations.

## 🚀 Features

- Upload and analyze PDF documents
- Ask natural language questions about document content
- Semantic search using vector embeddings
- Source citations for transparency and traceability
- Fully local inference using Ollama
- No paid API keys required
- Streamlit-based interactive UI

## 🏗️ Architecture

```text
PDF Upload
     │
     ▼
Text Extraction (PyPDF)
     │
     ▼
Document Chunking
     │
     ▼
Embeddings Generation
(nomic-embed-text)
     │
     ▼
ChromaDB Vector Store
     │
     ▼
Similarity Search
     │
     ▼
Llama 3.2 (Ollama)
     │
     ▼
Answer + Source Citations
```

## 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- Ollama
- Llama 3.2
- ChromaDB
- PyPDF
- Sentence Transformers

## 📂 Project Structure

```text
pdf-rag-chatbot/
│
├── app.py
├── requirements.txt
├── README.md
└── venv/
```

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/<your-username>/pdf-rag-chatbot.git
cd pdf-rag-chatbot
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama

Download and install Ollama:

https://ollama.com/download

### 5. Download Required Models

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 6. Run Application

```bash
streamlit run app.py
```

## 💡 Usage

1. Launch the Streamlit application.
2. Upload a PDF document.
3. Enter a question related to the document.
4. Receive an AI-generated answer along with supporting source excerpts.

### Example Questions

- What is the main objective of this paper?
- Summarize the methodology section.
- What conclusions were drawn?
- What are the key findings?

## 📸 Demo

Add screenshots or a short GIF here.

```text
screenshots/homepage.png
screenshots/demo.png
```

## 🔍 How RAG Works

Traditional LLMs rely only on their training data. This project uses Retrieval-Augmented Generation (RAG) to:

1. Retrieve relevant information from uploaded PDFs.
2. Provide the retrieved context to the LLM.
3. Generate grounded responses based on document content.

This approach improves accuracy and reduces hallucinations.

## 📈 Future Improvements

- Multi-PDF support
- Conversation memory
- Hybrid search (keyword + semantic)
- Document summarization
- Citation highlighting
- PDF export of chat history
- Agentic workflows using LangGraph

## 🎯 Resume Bullet

> Built a local Retrieval-Augmented Generation (RAG) chatbot using Streamlit, LangChain, ChromaDB, Ollama, and Llama 3.2 to answer questions from uploaded PDFs with source citations, eliminating the need for paid LLM APIs.

## 📄 License

MIT License

## 👤 Author

**Siya Singh**

- LinkedIn: https://linkedin.com/in/<your-profile>
- GitHub: https://github.com/siya0in
