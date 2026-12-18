

import requests

from config import OLLAMA_URL, EMBED_VODEL

def load_text(path: str):
    with open (path, encoding='utf-8') as f:
        return f.read()

def chunks_text(text: str, chunk_size: int = 500, overlap: int = 50) :
    """Режет текст на чанки с перекрытием."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start: end])
        start = end - overlap
    return chunks




if __name__ == "__main__":

    терминал
    touch sample.txt
    найти открывок какого произведения и вставить в файл (небольшой)

text = load_text('sample.txt')
chunks = chunks_text(text)
print (f 'Чанков: {len(chunks)}')
print(f 'Первый чанк (200 символов): {chunks[0][:200]}')

терминал
python rag_index.py