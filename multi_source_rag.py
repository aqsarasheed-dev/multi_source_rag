import os
import json
from pathlib import Path
from dotenv import load_dotenv

# ==========================================
# LangChain Imports
# ==========================================
from langchain_groq import ChatGroq

from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Multiple loaders (har file type ke liye ek)
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
    UnstructuredMarkdownLoader,
    WebBaseLoader,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS


# ==========================================
# 1. Load Environment Variables
# ==========================================
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env file")


# ==========================================
# 2. Initialize Gemini LLM
# ==========================================
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.1,  # Very low temp for factual accuracy
    groq_api_key=os.getenv("GROQ_API_KEY")
)
print("Groq LLM initialized!")


# ==========================================
# 3. SIMPLE MULTISOURCE LOADER
#    (ek hi function — extension check kar ke
#     sahi loader use karta hai)
# ==========================================
def load_file(file_path):
    """File ka extension dekh ke sahi loader se load karo."""
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        return PyPDFLoader(file_path).load()
    elif ext in [".docx", ".doc"]:
        return Docx2txtLoader(file_path).load()
    elif ext == ".txt":
        return TextLoader(file_path, encoding="utf-8").load()
    elif ext == ".csv":
        return CSVLoader(file_path).load()
    elif ext == ".md":
        return UnstructuredMarkdownLoader(file_path).load()
    elif ext == ".json":
        # JSON ke liye simple manual loader (jq dependency nahi chahiye)
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        content = json.dumps(data)
        from langchain_core.documents import Document
        return [Document(page_content=content, metadata={"source": file_path})]
    else:
        print(f"  ⚠️ Unsupported file type: {ext} — skip")
        return []


def load_web(url):
    """Web page load karo."""
    return WebBaseLoader([url]).load()


# ==========================================
# 4. LOAD ALL DOCUMENTS FROM 'data/' FOLDER
# ==========================================
DATA_DIR = "data"
WEB_URLS = [
    "https://python.langchain.com/docs/get_started/introduction",
]

all_documents = []

print("\n" + "=" * 50)
print("📁 Loading all documents...")
print("=" * 50)

# Step A: Local files
if os.path.exists(DATA_DIR):
    for file_path in Path(DATA_DIR).rglob("*"):
        if file_path.is_file():
            print(f"  📄 {file_path.name}")
            try:
                docs = load_file(str(file_path))
                all_documents.extend(docs)
                print(f"     ✅ {len(docs)} chunks loaded")
            except Exception as e:
                print(f"     ❌ Error: {e}")

# Step B: Web URLs
for url in WEB_URLS:
    print(f"  🌐 {url}")
    try:
        docs = load_web(url)
        all_documents.extend(docs)
        print(f"     ✅ {len(docs)} chunks loaded")
    except Exception as e:
        print(f"     ❌ Error: {e}")

print(f"\nTotal documents loaded: {len(all_documents)}")

if not all_documents:
    raise SystemExit("❌ Koi document nahi mila! 'data/' folder me files daalo.")


# ==========================================
# 5. Text Splitting (Chunking)
# ==========================================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=300,
)

chunks = splitter.split_documents(all_documents)
print(f"Total chunks created: {len(chunks)}")


# ==========================================
# 6. Google Embedding Model
# ==========================================
print("\nLoading Google Embedding Model...")
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=api_key,
)
print("Embedding Model Ready!")


# ==========================================
# 7. Create FAISS Vector DB + Save
# ==========================================
print("\nCreating FAISS Vector Database...")
vector_store = FAISS.from_documents(chunks, embeddings)

save_path = "./faiss_db"
vector_store.save_local(save_path)
print(f"FAISS saved to: {save_path}")
print("Documents in FAISS:", vector_store.index.ntotal)


# ==========================================
# 8. Interactive Q&A Loop
# ==========================================
print("\n" + "=" * 50)
print("🤖 Multisource RAG Assistant Ready!")
print("Type 'exit' or 'quit' to stop.")
print("=" * 50)

while True:
    user_query = input("\nYour Question: ").strip()

    if user_query.lower() in ["exit", "quit", "bye"]:
        print("Goodbye!")
        break

    if not user_query:
        continue

    print("\nSearching & generating answer...")

    # Step A: Top 3 relevant chunks retrieve karo
    retrieved_docs = vector_store.similarity_search(query=user_query, k=3)

    # Step B: Chunks ko context me combine karo (source filename ke saath)
    context_parts = []
    for doc in retrieved_docs:
        source = doc.metadata.get("source", "unknown")
        context_parts.append(f"[Source: {source}]\n{doc.page_content}")
    context = "\n\n".join(context_parts)

    # Step C: Prompt banao
    prompt = f"""
You are a helpful AI assistant. Answer the question using only the context below.
If the answer is not in the context, say: "This information is not available."

Context:
{context}

Question: {user_query}

Instructions:
1. Use the context to answer.
2. Cite the source file at the end: [Source: filename]

Answer:"""

    # Step D: Gemini se jawab lo
    response = llm.invoke(prompt)

    # Step E: Print
    print("\n--- AI Answer ---")
    print(response.text)
    print("-" * 40)