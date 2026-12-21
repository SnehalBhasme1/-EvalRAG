
import json
import re
from pathlib import Path

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DOCS_DIR = BASE_DIR / "data" / "source_docs" / "src" / "oss" / "langgraph"

OUTPUT_FILE = BASE_DIR / "data" / "chunks.jsonl"

# Markdown heading configuration
HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]

markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=HEADERS_TO_SPLIT_ON,
    strip_headers=False,
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50,
    length_function=len,
)


def load_markdown_files():
    """Load all Markdown and MDX documentation files."""

    files = list(DOCS_DIR.rglob("*.md"))
    files += list(DOCS_DIR.rglob("*.mdx"))

    documents = []

    for file_path in files:
        content = file_path.read_text(encoding="utf-8")

        if content.strip():
            documents.append((file_path, content))

    return documents


def split_documents(documents):
    """Split documents into heading-aware chunks."""

    all_chunks = []

    for file_path, content in documents:

        sections = markdown_splitter.split_text(content)

        for section in sections:

            chunks = text_splitter.split_text(section.page_content)

            for chunk in chunks:

                metadata = section.metadata.copy()

                heading = (
                    metadata.get("h3")
                    or metadata.get("h2")
                    or metadata.get("h1")
                    or "Introduction"
                )

                all_chunks.append({
                    "text": chunk,
                    "metadata": {
                        "source": str(file_path.relative_to(DOCS_DIR)),
                        "heading": heading,
                    }
                })

    return all_chunks


def save_chunks(chunks):
    """Save chunks as JSONL."""

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def main():

    print("Starting documentation ingestion...")

    documents = load_markdown_files()

    print(f"Documents loaded: {len(documents)}")

    chunks = split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    save_chunks(chunks)

    print(f"Chunks saved to: {OUTPUT_FILE}")

    if chunks:
        print("\nSample chunk:")
        print(chunks[0])


if __name__ == "__main__":
    main()
