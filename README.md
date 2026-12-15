# Parent-Child RAG for Legal Document Intelligence

### Context-Aware Question Answering from Large Legal Documents

A Retrieval-Augmented Generation (RAG) application that helps users extract relevant information from large legal PDF documents using **Parent-Child Chunk Retrieval**.

Built with FastAPI, Ollama, ChromaDB, LangChain Text Splitters and Llama 3.2.

---

## 1. Project Overview

Legal agreements and business contracts often contain lengthy sections, multiple clauses, payment conditions, confidentiality requirements and other important information.

Finding a specific answer manually can be time-consuming. Traditional RAG systems that retrieve only small text chunks can also lose important surrounding context.

This project explores a Parent-Child Retrieval approach to address that challenge.

Instead of searching large text chunks directly, the system searches smaller child chunks and retrieves their corresponding larger parent chunks. The larger context is then provided to the language model to generate a context-aware answer.

**Core idea: Search small, retrieve big, generate with context.**

## 2. Problem Statement

Large legal PDFs contain information distributed across multiple paragraphs and sections.

A conventional retrieval approach can face two challenges:

- Large chunks may contain too much unrelated information, reducing retrieval precision.
- Very small chunks may match a query accurately but lack the surrounding information required to understand the complete clause.

For example, a question about payment conditions may require understanding the payment deadline, payment procedure and late-payment consequences together.

Retrieving only one small sentence may not provide enough context for a meaningful answer.

### Our Solution

We implemented Parent-Child Chunk Retrieval.

- Parent chunks preserve larger sections of document context.
- Child chunks divide parent sections into smaller searchable units.
- Embeddings represent child chunks as numerical vectors.
- ChromaDB retrieves relevant child chunks based on semantic similarity.
- The corresponding parent chunks are fetched and passed to the LLM.

This approach aims to balance retrieval precision with contextual understanding.

## 3. How the System Works

### Document Processing Pipeline

1. Upload a legal PDF through the FastAPI endpoint.
2. Extract text from each PDF page using PyMuPDF.
3. Split the extracted page text into parent chunks.
4. Divide each parent chunk into smaller child chunks.
5. Generate embeddings for child chunks using Ollama's `nomic-embed-text`.
6. Store child embeddings, text and parent metadata in ChromaDB.
7. Save parent chunk information in a JSON file for later retrieval.

### Question Answering Pipeline

1. The user submits a question.
2. Generate an embedding for the question.
3. Perform similarity search against child embeddings in ChromaDB.
4. Retrieve the matching child chunks.
5. Use their parent IDs to locate the corresponding parent chunks.
6. Combine the retrieved parent context.
7. Pass the context and question to Llama 3.2.
8. Return the generated answer along with retrieved child and parent information.

## 4. System Architecture

```text
                 LEGAL PDF
                     |
                     v
              FastAPI Upload
                     |
                     v
             PDF Text Extraction
                  PyMuPDF
                     |
                     v
              Parent Chunking
               1000 Characters
                     |
                     v
              Child Chunking
                250 Characters
                     |
                     v
             Ollama Embeddings
              nomic-embed-text
                     |
                     v
                 ChromaDB
             Child Vector Storage
                     |
                     |
             USER QUESTION
                     |
                     v
             Query Embedding
                     |
                     v
             Child Similarity Search
                     |
                     v
             Matching Child Chunks
                     |
                     v
             Parent ID Mapping
                     |
                     v
             Retrieve Parent Context
                     |
                     v
                Llama 3.2
                     |
                     v
               FINAL ANSWER
```

## 5. Parent-Child Chunking Strategy

We use two levels of text splitting.

| Component | Chunk Size | Purpose |
|---|---:|---|
| Parent Chunk | 1000 characters | Preserve broader context |
| Child Chunk | 250 characters | Enable more focused retrieval |

**Parent Chunking**
- Chunk size: 1000
- Chunk overlap: 100

**Child Chunking**
- Chunk size: 250
- Chunk overlap: 30

The child chunks maintain a `parent_id` that connects them to their original parent chunk.

This relationship makes it possible to retrieve a larger context after finding a relevant smaller chunk.

Note: These are character-based chunk sizes, not token counts. The current implementation creates parent chunks separately for each PDF page.

## 6. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| FastAPI | REST API development |
| PyMuPDF | PDF text extraction |
| LangChain Text Splitters | Parent and child chunking |
| Ollama | Local model execution |
| nomic-embed-text | Text and query embeddings |
| ChromaDB | Vector storage and similarity search |
| Llama 3.2 | Context-based answer generation |
| Pydantic | Request data validation |
| Postman | API testing |
| Swagger UI | Interactive API documentation |

## 7. API Endpoints

### A. Upload Legal PDF

`POST /upload`

Uploads a PDF, extracts its text, creates parent and child chunks, generates embeddings and stores the processed data.

**Postman configuration**

- Method: POST
- Body: form-data
- Key: `file`
- Type: File
- Value: Select a PDF document

**Example response**

```json
{
  "message": "PDF uploaded and processed successfully",
  "filename": "sample_legal_agreement.pdf",
  "total_pages": 10,
  "parent_chunks": 10,
  "child_chunks": 40,
  "embeddings_generated": 40,
  "stored_in": "ChromaDB"
}
```

The counts above are illustrative. Actual results depend on the uploaded document.

### B. Parent-Child Search

`POST /parent-child-search`

Accepts a user question, searches matching child chunks, retrieves their parent contexts and generates an answer.

**Request body**

```json
{
  "question": "Explain the payment process, payment deadline, and consequences of late payment."
}
```

**Example response structure**

```json
{
  "question": "Explain the payment process...",
  "retrieved_child_chunks": [
    "Matching child text..."
  ],
  "retrieved_parent_chunks": [
    {
      "parent_id": "example-parent-id",
      "filename": "sample_legal_agreement.pdf",
      "page_number": 3,
      "context": "Larger parent chunk..."
    }
  ],
  "answer": "The payment terms are..."
}
```

### C. Health Check

`GET /`

Checks whether the API application is running.

## 8. Project Structure

```text
parent-child-rag-legal-assistant/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── documents/
│   └── Uploaded PDF files
│
├── chroma_db/
│   └── ChromaDB persistent storage
│
└── parent_storage.json
    └── Persisted parent chunk information
```

The `documents/`, `chroma_db/` and `parent_storage.json` entries are runtime-generated data. They should not be committed to the public repository by default.

## 9. Installation and Setup

### Prerequisites

- Python 3.10 or above
- Ollama installed
- Git
- Postman (optional)
- VS Code (recommended)

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/parent-child-rag-legal-assistant.git

cd parent-child-rag-legal-assistant
```

### Step 2: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 3: Download Ollama models

```bash
ollama pull nomic-embed-text

ollama pull llama3.2
```

If Ollama is already running, you do not need to start another server instance.

### Step 4: Run the application

```bash
uvicorn main:app --reload
```

### Step 5: Open API documentation

Swagger UI:

http://127.0.0.1:8000/docs

API Home:

http://127.0.0.1:8000/

## 10. Testing with Postman

The application can be tested using both Swagger UI and Postman.

**PDF Upload**

```text
POST http://127.0.0.1:8000/upload
```

Body → form-data → `file` → Select PDF.

**Ask a Question**

```text
POST http://127.0.0.1:8000/parent-child-search
```

Body → raw → JSON:

```json
{
  "question": "What are the confidentiality obligations of both parties?"
}
```

### Suggested Test Questions

1. What are the payment terms?
2. What happens if a payment is delayed?
3. Explain the confidentiality obligations and data-handling requirements.
4. What are the conditions for terminating the agreement?
5. Explain the renewal process and notice requirements.
6. What happens after the agreement ends?
7. What is the employee salary mentioned in the agreement?

The last question can be used to test how the application responds when requested information is not present in the uploaded document.

## 11. What We Learned

This project helped us understand and implement several important concepts in practical RAG development.

**Retrieval-Augmented Generation**
- Understood how retrieval and generation work together.
- Learned how document context is supplied to an LLM.
- Explored why retrieval quality affects answer quality.

**Parent-Child Chunking**
- Understood the difference between parent and child chunks.
- Learned how chunk size and overlap affect retrieval.
- Implemented parent-child ID mapping.

**Embeddings and Vector Databases**
- Learned how text is converted into numerical embeddings.
- Implemented local embeddings using Ollama.
- Stored and searched vector representations using ChromaDB.
- Understood semantic similarity search.

**Local LLM Integration**
- Integrated Llama 3.2 through Ollama.
- Passed retrieved document context into an LLM prompt.
- Practised generating answers grounded in retrieved context.

**Backend and API Development**
- Built REST API endpoints using FastAPI.
- Implemented PDF uploads and extraction.
- Validated API requests using Pydantic.
- Tested endpoints using Swagger UI and Postman.
- Implemented persistent vector and parent-context storage.

## 12. Current Limitations and Future Improvements

The current version is a learning prototype. Some areas can be improved:

- Add document-level filtering so queries search only the intended uploaded document.
- Improve persistent parent storage using a database.
- Add OCR support for scanned PDFs.
- Implement configurable Top-K retrieval and similarity thresholds.
- Add reranking to improve retrieval relevance.
- Improve source citations and page-level answer traceability.
- Add user authentication and document access control.
- Build a simple frontend for document upload and question answering.
- Add automated evaluation for retrieval quality and answer faithfulness.

## 13. Key Takeaway

The main learning from this project is that retrieving a relevant sentence is not always enough to answer a question accurately.

By searching smaller child chunks and retrieving their corresponding parent context, we explored a practical approach to improving contextual retrieval in RAG applications.

This project strengthened our understanding of document processing, embeddings, vector databases, retrieval strategies, local LLM integration and API development.

---

**Project Category:** Generative AI | Retrieval-Augmented Generation | Natural Language Processing

**Built with:** Python · FastAPI · Ollama · ChromaDB · LangChain · Llama 3.2

**Disclaimer:** This is an educational document-retrieval prototype. It is not a legal advisor and should not be used as a substitute for professional legal review.
