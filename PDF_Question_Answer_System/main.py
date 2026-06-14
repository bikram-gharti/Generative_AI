import os
import fitz
import chromadb
from groq import Groq
from dotenv import load_dotenv
from typing import List, Tuple
from sentence_transformers import SentenceTransformer

load_dotenv()

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# ---------------- Groq Client ----------------
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ---------------- Vector DB ----------------
chroma_client = chromadb.Client()
collection = None


# ========== PDF EXTRACTION ==========
def extract_text_from_pdf(pdf_path: str) -> str:
    text = ""
    doc = fitz.open(pdf_path)

    for page_num, page in enumerate(doc, 1):
        page_text = page.get_text("text").strip()
        if page_text:
            text += f"\n--- Page {page_num} ---\n{page_text}"

    return text


# ========== CHUNKING ==========
def chunk_text(text: str, chunk_size=800, overlap=150):
    chunks = []
    start = 0
    i = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]

        page = "Unknown"
        if "--- Page" in chunk:
            try:
                page = chunk.split("--- Page")[-1].split(" ---")[0]
            except:
                pass

        chunks.append({
            "id": f"chunk_{i}",
            "text": chunk,
            "page": page
        })

        start += chunk_size - overlap
        i += 1

    return chunks


# ========== VECTOR DB ==========
def create_vector_db(chunks, name="pdf_docs"):
    global collection

    try:
        try:
            chroma_client.delete_collection(name=name)
        except:
            pass

        collection = chroma_client.create_collection(name=name)

        for c in chunks:
            embedding = embedding_model.encode(
                c["text"]
            ).tolist()

            collection.add(
                documents=[c["text"]],
                embeddings=[embedding],
                metadatas=[{"page": c["page"]}],
                ids=[c["id"]]
            )

        return collection

    except Exception as e:
        print("Vector DB error:", e)
        return None


# ========== SEARCH ==========
def search_chunks(query: str, top_k=3):
    if not collection:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )

    return [
        (doc, meta.get("page", "Unknown"))
        for doc, meta in zip(results["documents"][0], results["metadatas"][0])
    ]


# ========== PROMPT ==========
def build_prompt(question, chunks):

    context = "\n\n".join(
        f"[Page {p}]\n{t}"
        for t, p in chunks
    )

    return f"""
You are an expert document analyst.

Use ONLY the supplied context.

Context:
{context}

Question:
{question}

Instructions:

1. Carefully analyze all context.
2. Combine information from multiple sections if needed.
3. Explain reasoning clearly.
4. Mention page numbers.
5. If information is missing, say:
   "I could not find this in the document."

Answer:
"""


# ========== MAIN QA ==========
def answer_question(question: str, top_k=3):
    chunks = search_chunks(question, top_k)

    if not chunks:
        return {
            "answer": "No relevant info found.",
            "sources": []
        }

    prompt = build_prompt(question, chunks)

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": list(set([f"Page {p}" for _, p in chunks]))
    }


# ========== PIPELINE ==========
def process_pdf_and_setup(pdf_path: str):
    text = extract_text_from_pdf(pdf_path)

    if not text:
        return False, "Empty PDF"

    chunks = chunk_text(text)
    create_vector_db(chunks)

    return True, "Ready"