# EvalRAG — Reliable RAG Agent with Evaluation Harness

EvalRAG is a Retrieval-Augmented Generation (RAG) application designed to provide reliable, citation-backed answers from technical documentation.

It uses a LangGraph-based workflow to retrieve relevant documents, generate answers, verify citations, and abstain when reliable information cannot be found.

## Key Features

- **Document Retrieval:** Retrieves relevant context from a ChromaDB vector database.
- **LLM-powered Generation:** Generates answers using Groq-hosted LLMs.
- **Citation Verification:** Checks whether generated answers contain supporting citations.
- **Retry Mechanism:** Regenerates answers when verification fails.
- **Abstention:** Avoids providing unsupported answers when reliable information is unavailable.
- **Evaluation Harness:** Supports testing RAG answer quality and reliability using evaluation questions.

## Architecture

The application follows a multi-step LangGraph workflow:

```text
User Question
     |
     v
Document Retrieval
     |
     v
Answer Generation
     |
     v
Citation Verification
     |
     +---- Verified ----> Final Answer
     |
     +---- Failed ------> Retry Generation
                              |
                              v
                         Max Retries
                              |
                              v
                           Abstain
```

## Tech Stack

- Python
- LangChain
- LangGraph
- ChromaDB
- Sentence Transformers
- Groq API
- FastAPI
- Pytest
- Docker

## Project Structure

```text
evalrag/
├── app/
│   ├── graph.py
│   ├── nodes.py
│   ├── retriever.py
│   ├── run_rag.py
│   └── state.py
├── ingestion/
│   ├── ingest.py
│   ├── build_vector_db.py
│   └── check_vector_db.py
├── eval/
├── tests/
├── requirements.txt
├── .env.example
└── README.md
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/SnehalBhasme1/evalrag.git
cd evalrag
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

### 5. Run the application

```bash
PYTHONPATH=. python -m app.run_rag
```

## Example

**Question:**

What is LangGraph and what are its main capabilities?

The application retrieves relevant documentation, generates an answer, verifies its citations, and returns the result along with verification status.

Example output fields:

- Generated Answer
- Citations
- Verified
- Abstained
- Retries

## Testing

Run the test suite using:

```bash
PYTHONPATH=. pytest
```

## Future Improvements

- Expand the evaluation dataset.
- Add quantitative retrieval and answer-quality metrics.
- Compare multiple LLMs.
- Improve citation-level factual verification.
- Add a FastAPI interface and Docker deployment.

## Author

**Snehal Bhasme**

- GitHub: [SnehalBhasme1](https://github.com/SnehalBhasme1)

---

*Built to explore reliable RAG systems, citation verification, and LLM evaluation.*
