# EvalRAG — Reliable RAG Agent with Evaluation Harness

EvalRAG is a Retrieval-Augmented Generation (RAG) application designed to provide citation-backed answers from LangGraph technical documentation.

The system uses a stateful LangGraph workflow with semantic retrieval, LLM-powered generation, citation validation, bounded retries, and abstention mechanisms to reduce unsupported responses.

## Key Features

- **Semantic Retrieval:** Searches 2,301 documentation chunks using sentence embeddings and ChromaDB.
- **Heading-Aware Chunking:** Processes Markdown and MDX documents while preserving source and heading metadata.
- **LLM-Powered Generation:** Generates context-grounded answers using Groq-hosted LLMs.
- **Citation Validation:** Validates citation references against retrieved document chunks.
- **Retry Mechanism:** Regenerates answers when citation validation fails.
- **Abstention:** Returns a fallback response when sufficient evidence cannot be retrieved or validation fails.
- **Evaluation Harness:** Automatically evaluates in-domain and out-of-domain questions.
- **Performance Monitoring:** Tracks execution latency, citation validation, abstention, and evaluation results.

## Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Semantic Retrieval]
    B --> C{Relevant Context?}
    C -->|No| H[Abstain]
    C -->|Yes| D[LLM Generation]
    D --> E[Citation Validation]
    E -->|Valid Answer| F[Final Response]
    E -->|Abstention| H
    E -->|Invalid Citations| G{Retry Limit Reached?}
    G -->|No| D
    G -->|Yes| H
```

## Document Ingestion Pipeline

```mermaid
flowchart LR
    A[LangGraph Documentation] --> B[Heading-Aware Chunking]
    B --> C[JSONL Dataset]
    C --> D[Sentence Transformer]
    D --> E[ChromaDB]
```

## Tech Stack

- Python
- LangChain
- LangGraph
- ChromaDB
- Sentence Transformers
- Groq API
- Python-dotenv

## Technical Configuration

| Parameter | Configuration |
|---|---|
| Knowledge base | LangGraph documentation |
| Indexed chunks | 2,301 |
| Chunk size | 512 characters |
| Chunk overlap | 50 characters |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| Similarity metric | Cosine |
| Retrieval Top-K | 3 |
| Similarity threshold | 0.25 |
| Default LLM | openai/gpt-oss-120b |
| Temperature | 0 |
| Maximum generation tokens | 500 |

## Project Structure

```text
EvalRAG/
├── app/
│   ├── __init__.py
│   ├── graph.py
│   ├── nodes.py
│   ├── retriever.py
│   ├── run_rag.py
│   └── state.py
├── data/
│   └── chunks.jsonl
├── ingestion/
│   ├── ingest.py
│   ├── build_vector_db.py
│   └── check_vector_db.py
├── eval/
│   ├── __init__.py
│   ├── questions.json
│   ├── run_eval.py
│   └── results.json
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/SnehalBhasme1/EvalRAG.git
cd EvalRAG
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

```bash
cp .env.example .env
```

Update `.env` with your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Never commit your actual API credentials.

### 5. Build the vector database

```bash
python -m ingestion.build_vector_db
```

The repository includes the processed documentation dataset in `data/chunks.jsonl`. The vector database is generated locally using this dataset.

The embedding model may be downloaded during the first execution.

### 6. Run the application

```bash
python -m app.run_rag
```

## Example Output

```text
Question: What is LangGraph?

Answer: LangGraph is a framework for orchestrating
LLM-based applications. It provides features such
as durable execution, streaming, and
human-in-the-loop capabilities [1].

Citations: ['1']
Verified: True
Abstained: False

Sources:
[1] overview.mdx - Introduction
```

The example is a shortened illustration of the application's response format.

## Evaluation Harness

The evaluation dataset contains:

- 7 in-domain questions about LangGraph.
- 3 out-of-domain questions to evaluate abstention behavior.

Run the evaluation:

```bash
python -m eval.run_eval
```

Results are saved to `eval/results.json`.

### Benchmark Results

| Metric | Result |
|---|---:|
| Total evaluation questions | 10 |
| Completed questions | 10 |
| Passed questions | 9 |
| Pipeline pass rate | 90% |
| Citation verification rate | 80% |
| In-domain citation-validation success | 7/7 |
| Expected abstention success | 66.67% |
| Average execution latency | 0.84 seconds |
| Execution errors | 0 |

These results represent an observed evaluation run. Latency excludes initial model loading and may vary across environments and API requests.

The pipeline pass rate measures expected citation-validation and abstention behavior, not factual answer accuracy.

## Known Limitations

- Citation validation checks citation references rather than semantic faithfulness.
- Abstention classification can fail when the model expresses insufficient evidence while including valid citation references.
- The current evaluation dataset is limited to 10 questions.
- The retry counter currently includes the initial generation attempt.
- The original documentation checkout is not bundled; the processed dataset is provided for vector database reconstruction.
- Installation in a fresh environment has not yet been independently validated.

## Future Improvements

- Expand the evaluation dataset with ground-truth answers.
- Implement LLM-as-a-Judge evaluation.
- Add retrieval relevance and answer faithfulness metrics.
- Improve abstention detection and retry tracking.
- Explore hybrid search and reranking.
- Develop a FastAPI interface.
- Add automated tests, Docker deployment, and CI/CD.

## Author

**Snehal Bhasme**

GitHub: [SnehalBhasme1](https://github.com/SnehalBhasme1)

---

Built to explore reliable RAG architectures, LLM evaluation, semantic retrieval, and stateful AI workflows.