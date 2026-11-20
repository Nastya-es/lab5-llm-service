"""RAG: индексация документов - chunking, embeddings, ChromaDB."""
import requests
import chromadb
from config import OLLAMA_URL, EMBED_MODEL


def load_text(path: str):
    with open(path, encoding='utf-8') as f:
        return f.read()


def chunks_text(text: str, chunk_size: int = 500, overlap: int = 50):
    """режет текст на чанки с перекрытием"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def embed(texts: list[str]):
    """Считает эмбеддинги через Ollama."""
    res = requests.post(
        f'{OLLAMA_URL}/api/embed',
        json={'model': EMBED_MODEL, 'input': texts},
        timeout=60
    )
    res.raise_for_status()
    return res.json()['embeddings']


def build_index(chunks: list[str], persist_dir: str = './chroma_db'):
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection('docs')
    if collection.count() == 0:
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        vectors = embed(chunks)
        collection.add(ids=ids, embeddings=vectors, documents=chunks)
    return collection


def search(query: str, k: int = 3, persist_dir: str = './chroma_db'):
    """Ищет top-k чанков, ближайших к запросу"""
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection('docs')
    vector = embed([query])[0]
    res = collection.query(query_embeddings=[vector], n_results=k)
    return res['documents'][0]


if __name__ == "__main__":
    text = load_text('sample.txt')
    chunks = chunks_text(text)
    print(f'Чанков: {len(chunks)}')
    print(f'Первый чанк (200 символов): {chunks[0][:200]}')
    collection = build_index(chunks)
    print(f'В коллекции: {collection.count()}')
    found = search('О чем этот документ?', k=3)
    print(f'Найдено чанков: {len(found)}')