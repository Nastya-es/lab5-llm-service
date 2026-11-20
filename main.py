"""FASTAPI-микросервис для работы с локальной LLM"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from ollama_client import check_ollama, generate, DEFAULT_MODEL
from rag_index import search

app = FastAPI(
    title='LLM Microservice',
    version='1.0',
    description='Сервис-обертка над локальной Ollama'
)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000,
                        description='Текст промпта')
    temperature: float = Field(0.7, ge=0.0, le=1.0,
                               description='Температура')


class GenerateResponse(BaseModel):
    response: str
    model: str
    duration_sec: float


class HealthResponse(BaseModel):
    status: str
    ollama: str


class RagRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000,
                       description='Текст запроса')
    k: int = Field(3, ge=1, le=10,
                   description='Количество чанков в top-k')


class RagResponse(BaseModel):
    answer: str
    sources: list[str]
    model: str


@app.post('/generate', response_model=GenerateResponse)
def generate_endpoint(req: GenerateRequest):
    try:
        res = generate(req.prompt, temperature=req.temperature)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f'Ollama error: {e}')
    return GenerateResponse(**res)


@app.get('/health', response_model=HealthResponse)
def health():
    if check_ollama():
        return HealthResponse(status='ok', ollama='reachable')
    return HealthResponse(status='degraded', ollama='unreachable')


@app.post('/rag/query', response_model=RagResponse)
def rag_query(req: RagRequest):
    try:
        chunks = search(req.query, k=req.k)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f'Index error: {e}')
    if not chunks:
        raise HTTPException(status_code=404, detail='No relevant chunks')
    context = '\n'.join(chunks)
    prompt = (
        'Ответь на вопрос, используя только контекст ниже. '
        'Если ответа в контексте нет - скажи об этом.\n'
        f'Контекст:\n{context}\nВопрос: {req.query}'
    )
    try:
        res = generate(prompt, temperature=0.2)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f'Ollama error: {e}')
    return RagResponse(
        answer=res['response'],
        sources=chunks,
        model=res['model']
    )