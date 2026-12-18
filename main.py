"""FasrAPI-микросервис для работы с локальной LLM."""

import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field5

from ollama_client import check_ollama, generate, DEFAULT_MODEL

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
    responce: str
    model: str
    duration_sec: float  


class HealthResponse(BaseModel):
    status: str
    ollama: str
    
@app.post('/generate', response_model=GenerateResponse)
def generate_endpoint(req: GenerateRequest):
    try:
        res = generate(req.prompt, temperature=req.temperature)
    except Exception as e: 
        raise HTTPException (status_code=503, detail=f'Ollama error: {e}')
    return GenerateResponse(**res)


@app.get('/health', response_model=HealthResponse)
def health():
    if check_ollama(): 
        return HealthResponse(status='ok', ollama='rechable')
    return HealthResponse(status='degraded', ollama='unreachable')
