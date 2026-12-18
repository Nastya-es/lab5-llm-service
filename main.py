"""FastAPI-микросервис для работы с локальной LLM и RAG."""

import requests

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from config import DEFAULT_MODEL
from agent import run_agent


from ollama_client import check_ollama, generate
from rag_index import search, load_text, chunks_text, build_index

app = FastAPI(
    title='LLM Microservice',
    version='1.0',
    description='Сервис-обертка над локальной Ollama'
)

class GenerateRequest(BaseModel):
    prompt: str = Field(
        ..., min_length=1, max_length=2000,
        description='Текст промта'
    )
    temperature: float = Field(
        0.7, ge=0.0, le=1.0,
        description='Температура'
    )

class GenerateResponse(BaseModel):
    response: str
    model: str
    duration_sec: float

class HealthResponse(BaseModel):
    status: str
    ollama: str

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description='Поисковый запрос')
    k: int = Field(3, ge=1, le=10, description='Количество чанков')

class SearchResponse(BaseModel):
    answer: str
    context: list[str]
    model: str


class AgentRequest(BaseModel):
    message: str = Field(
        ..., min_length=1, max_length=2000,
        description='Сообщение пользователя'
    )
    max_steps: int = Field(
        5, ge=1, le=10,
        description='Максимальное число шагов агента'
    )


class AgentResponse(BaseModel):
    answer: str
    steps: int
    model: str


@app.post('/generate', response_model=GenerateResponse)
def generate_endpoint(req: GenerateRequest):
    try:
        res = generate(req.prompt, temperature=req.temperature)
    except (requests.exceptions.RequestException, requests.exceptions.HTTPError) as e:
        raise HTTPException(status_code=503, detail=f'Ollama error: {e}')
    return GenerateResponse(**res)


@app.get('/health', response_model=HealthResponse)
def health():
    if check_ollama():
        return HealthResponse(status='ok', ollama='reachable')
    return HealthResponse(status='degraded', ollama='unreachable')


@app.post('/rag/query', response_model=SearchResponse)
def rag_query_endpoint(req: SearchRequest):
    try:
        chunks = search(req.query, k=req.k)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f'Index error: {e}')
    if not chunks:
        raise HTTPException(status_code=503, detail='Index error: Collection [docs] does not exist')
    context = '\n\n'.join(chunks)
    prompt = (
        f'Ответь на вопрос, используя только контекст ниже.\n\n'
        f'Контекст:\n{context}\n\nВопрос: {req.query}'
    )
    try:
        res = generate(prompt, temperature=0.0)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f'Ollama error: {e}')
    return SearchResponse(answer=res['response'], context=chunks, model=res['model'])


@app.post('/search', response_model=SearchResponse, include_in_schema=False)
def search_endpoint(req: SearchRequest):
    """Алиас для /rag/query (оставлен для обратной совместимости)."""
    return rag_query_endpoint(req)


@app.post('/index')
def index_endpoint():
    """Индексирует sample.txt в ChromaDB."""
    try:
        text = load_text("sample.txt")
        chunks = chunks_text(text)
        collection = build_index(chunks)
        return {"status": "indexed", "chunks": len(chunks), "in_collection": collection.count()}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f'Index error: {e}')

@app.post('/agent', response_model=AgentResponse)
def agent_endpoint(req: AgentRequest):
    """Эндпоинт агента с инструментами calc и search."""
    try:
        answer, steps = run_agent(req.message, max_steps=req.max_steps)
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=503, detail=f'Ollama error: {e}')
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Agent error: {e}')
    return AgentResponse(answer=answer, steps=steps, model=DEFAULT_MODEL)    