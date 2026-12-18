"""
Модуль для работы с локальной Ollama через HTTP API.
"""
import time
import requests

OLLAMA_URL = 'http://127.0.0.1:11434'
DEFAULT_MODEL = 'llama3.2:1b'


def check_ollama() -> bool:
    """Проверяет, что Ollama запущена и отвечает."""
    try:
        r = requests.get(f'{OLLAMA_URL}/api/tags', timeout=3)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False


def list_models() -> list[str]:
    """Возвращает список имен доступных моделей."""
    r = requests.get(f'{OLLAMA_URL}/api/tags', timeout=3)
    r.raise_for_status()
    return [s["name"] for s in r.json().get('models', [])]


def generate(
    promt: str, temperature: float = 0.7, 
    model: str = DEFAULT_MODEL
) -> dict:
    """Отправляет промпт в Ollama и возвращает ответ."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream" : False,
        "options": {"temperature"}
    }
    t0=time.time()
    r = requests.post(f'{OLLAMA_URL}/api/generate', timeout=120, json=payload)
    t_finish = time.time() - t0
    r.raise_for_status()

    return {
        "response": r.json().get("response", ""),
        "model": model, 
        "duration_sec": t_finish
    }

    if __name__ == "__main__": 
        print("Ollama доступна", check_ollama())
        print("Модели", list_models)
        print()
        result = generate("Что такое GIGO? Ответь в 2-3 предложениях.")
        print(result["response"])
        print('Время ответа:', result["duration_sec"])
