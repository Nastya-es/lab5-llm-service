import os

OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434')
DEFAULT_MODEL = os.getenv('DEFAULT_MODEL', 'llama3.2:1b')
EMBED_MODEL = os.getenv('EMBED_MODEL', 'all-minilm:latest')