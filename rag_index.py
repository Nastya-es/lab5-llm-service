"""RAG: Индексация документов - chunking, emmbeddings, ChromDB"""

import requests
import chromadb

from config import OLLAMA_URL, EMBED_MODEL

def load_text(path: str):
    with open(path, encoding="utf-8") as f:
        return f.read()


def embed(texts: list[str]):
    """Считает эмбеддинги через Ollama."""
    if not texts:
        return []
    res = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": texts
        },
        timeout=60
    )
    res.raise_for_status()
    return res.json()["embeddings"]

def build_index(chunks: list[str], persist_dir: str = "./chroma_db"):
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection("docs")
    # очищаем старые данные, чтобы не оставалось дубликатов от прежних запусков
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
    vectors = embed(chunks)
    collection.upsert(
        ids=[f"chunk - {i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=vectors,
    )
    return collection


def search(query: str, k: int = 3, persist_dir: str = "./chroma_db"):
    """Ищет top-k чанков, ближайших к запросу."""
    client = chromadb.PersistentClient(path=persist_dir)
    try:
        collection = client.get_collection("docs")
    except Exception as e:
        raise RuntimeError(f'Collection [docs] does not exist') from e
    vector = embed([query])[0]
    res = collection.query(query_embeddings=[vector], n_results=k)
    return res["documents"][0]



def chunks_text(text: str, chunk_size: int = 500, overlap: int = 50):
    """Режет текст на чанки с перекрытием."""
    if chunk_size <= 0:
        raise ValueError("chunk_size должен быть > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap должен быть в диапазоне [0, chunk_size)")
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

if __name__ == "__main__":
    text = load_text("sample.txt")
    chunks = chunks_text(text)
    print(f"Чанков: {len(chunks)}")
    print(chunks[0][:200])
    collection = build_index(chunks)
    print(f"В коллекции: {collection.count()}")

    found = search("О чём этот документ?", k=3) # k = 3 || 5
    print(f"Найдено чанков: {len(found)}")
