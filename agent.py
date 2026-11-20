"""Простой агент: LLM + Tools + Memory."""

import json

from ollama_client import generate


def calc(expression: str):
    """Считает арифметческое выражение."""
    return str(eval(expression))


TOOLS = {
    'calc': calc
}

if __name__ == '__main__':
    print(calc('2+2'))
    print(calc('259*475'))