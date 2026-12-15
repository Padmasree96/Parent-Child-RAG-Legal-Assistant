
import os
import json
import uuid

import fitz
import chromadb

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama


# ==========================================
# 1. INITIALIZE FASTAPI
# ==========================================

app = FastAPI(
    title="Parent-Child RAG Legal Assistant",
    description="Legal PDF question answering using Parent-Child RAG",
    version="1.0.0"
)


# ==========================================
# 2. CONNECT OLLAMA MODELS
# ==========================================

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)


# ==========================================
# 3. INITIALIZE CHROMADB
# ==========================================

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="parent_child_legal_v1"
)


# ==========================================
# 4. CREATE STORAGE
# ==========================================

os.makedirs("documents", exist_ok=True)

PARENT_STORAGE_FILE = "parent_storage.json"

if os.path.exists(PARENT_STORAGE_FILE):

    with open(PARENT_STORAGE_FILE, "r", encoding="utf-8") as file:
        parent_storage = json.load(file)

else:
    parent_storage = {}


def save_parent_storage():

    with open(PARENT_STORAGE_FILE, "w", encoding="utf-8") as file:
        json.dump(parent_storage, file, indent=4)


# ==========================================
# 5. CREATE PARENT CHUNKS
# ==========================================

def create_parent_chunks(text, filename, page_number):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    chunks = splitter.split_text(text)

    parent_chunks = []

    for chunk in chunks:

        parent_id = str(uuid.uuid4())

        parent_chunks.append({
            "parent_id": parent_id,
            "text": chunk,
            "filename": filename,
            "page_number": page_number
        })

    return parent_chunks


# ==========================================
# 6. CREATE CHILD CHUNKS
# ==========================================

def create_child_chunks(parent_chunks):

    child_data = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=250,
        chunk_overlap=30
    )

    for parent in parent_chunks:

        # Store parent information
        parent_storage[parent["parent_id"]] = {
            "text": parent["text"],
            "filename": parent["filename"],
            "page_number": parent["page_number"]
        }

        # Split parent into smaller child chunks
        children = splitter.split_text(parent["text"])

        for child_text in children:

            child_data.append({
                "child_id": str(uuid.uuid4()),
                "parent_id": parent["parent_id"],
                "text": child_text,
                "filename": parent["filename"],
                "page_number": parent["page_number"]
            })

    return child_data


# ==========================================
# 7. PDF UPLOAD ENDPOINT
# ==========================================

@app.post("/upload", tags=["Document Upload"])
async def upload_pdf(file: UploadFile = File(...)):

    # Check PDF extension
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file"
        )

    pdf_data = await file.read()

    if not pdf_data:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    try:

        # Open PDF
        pdf_document = fitz.open(
        stream=pdf_data,
        filetype="pdf"
    )

        # Get total PDF pages
        total_pages = len(pdf_document)

        # Get filename
        filename = os.path.basename(file.filename)

        # Store all parent chunks
        all_parent_chunks = []

        # Extract text page by page
        for page_index, page in enumerate(pdf_document):

            page_text = page.get_text()

            if page_text.strip():

                parent_chunks = create_parent_chunks(
                    page_text,
                    filename,
                    page_index + 1
                )

                all_parent_chunks.extend(parent_chunks)

        pdf_document.close()

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=f"Unable to process PDF: {str(e)}"
        )

    if not all_parent_chunks:

        raise HTTPException(
            status_code=400,
            detail="No readable text found in this PDF"
        )

    # Create child chunks
    child_chunks = create_child_chunks(all_parent_chunks)

    if not child_chunks:

        raise HTTPException(
            status_code=400,
            detail="Unable to create child chunks"
        )

    try:

        # Extract child texts
        child_texts = [
            child["text"]
            for child in child_chunks
        ]

        # Extract child IDs
        child_ids = [
            child["child_id"]
            for child in child_chunks
        ]

        # Create metadata
        child_metadatas = [
            {
                "parent_id": child["parent_id"],
                "filename": child["filename"],
                "page_number": child["page_number"]
            }
            for child in child_chunks
        ]

        # Generate child embeddings
        child_embeddings = embeddings.embed_documents(
            child_texts
        )

        # Store child embeddings in ChromaDB
        collection.add(
            ids=child_ids,
            embeddings=child_embeddings,
            documents=child_texts,
            metadatas=child_metadatas
        )

        # Save PDF
        file_path = os.path.join("documents", filename)

        with open(file_path, "wb") as saved_file:
            saved_file.write(pdf_data)

        # Save parent chunks permanently
        save_parent_storage()

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Document storage failed: {str(e)}"
        )

    return {
        "message": "PDF uploaded and processed successfully",
        "filename": filename,
        "total_pages": len(pdf_document) if not pdf_document.is_closed else len(all_parent_chunks),
        "parent_chunks": len(all_parent_chunks),
        "child_chunks": len(child_chunks),
        "embeddings_generated": len(child_embeddings),
        "stored_in": "ChromaDB"
    }


# ==========================================
# 8. SEARCH REQUEST MODEL
# ==========================================

class SearchRequest(BaseModel):

    question: str


# ==========================================
# 9. PARENT-CHILD SEARCH ENDPOINT
# ==========================================

@app.post("/ask", tags=["RAG Search"])
async def parent_child_search(request: SearchRequest):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Please enter a question"
        )

    if collection.count() == 0:

        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF before searching"
        )

    try:

        # Generate query embedding
        query_embedding = embeddings.embed_query(question)

        # Search matching child chunks
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(3, collection.count())
        )

        child_documents = results["documents"][0]
        child_metadatas = results["metadatas"][0]

        # Retrieve corresponding parent chunks
        retrieved_parents = []
        seen_parent_ids = set()

        for metadata in child_metadatas:

            parent_id = metadata["parent_id"]

            if parent_id in seen_parent_ids:
                continue

            seen_parent_ids.add(parent_id)

            parent = parent_storage.get(parent_id)

            if parent:

                retrieved_parents.append({
                    "parent_id": parent_id,
                    "filename": parent["filename"],
                    "page_number": parent["page_number"],
                    "context": parent["text"]
                })

        if not retrieved_parents:

            raise HTTPException(
                status_code=404,
                detail="Parent context not found. Please upload the PDF again."
            )

        # Combine parent context
        context = "\n\n".join(
            parent["context"]
            for parent in retrieved_parents
        )

        # Create LLM prompt
        prompt = f"""
You are a legal document assistant.

Answer the user's question using only the provided document context.

Do not make up information.
If the answer is not available, say:
"The information is not available in the uploaded document."

Document Context:
{context}

Question:
{question}

Answer:
"""

        # Generate answer
        response = llm.invoke(prompt)

        return {
            "question": question,
            "retrieved_child_chunks": child_documents,
            "retrieved_parent_chunks": retrieved_parents,
            "answer": response.content
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Search failed: {str(e)}"
        )


# ==========================================
# 10. HOME ENDPOINT
# ==========================================

@app.get("/", tags=["General"])
def home():

    return {
        "message": "Parent-Child RAG Legal Assistant is running",
        "status": "Active",
        "available_endpoints": [
            "/upload",
            "/parent-child-search",
            "/docs"
        ]
    }
