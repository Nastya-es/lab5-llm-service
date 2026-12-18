import json

from ollama_client import generate

def calc(expression: str):
    """Считает арифметическе выражение."""
    return str(eval(expression))


TOOLS = {
    'calc': calc
}

SYSTEM_PROMPT = (
'Ты — ассистент с инструментами. Доступны: calc(expression). '
'Если нужен расчёт — ответь СТРОГО JSON: '
'{"tool": "calc", "arg": "2+2"}. '
'Если в диалоге уже есть строка "Результат calc: ..." — '
'НЕ вызывай инструмент снова, дай финальный ответ текстом. '
'Если инструмент не нужен — ответь обычным текстом.'
)

def run_agent(user_message: str, max_steps=5):
    memory = [f'Пользователь: {user_message}']
    for step in range(max_steps):
        prompt = (SYSTEM_PROMPT +
                  '\n\n' + '\n'.join(memory) +
                  '\n Ассистент: ')
        raw = generate(prompt, temperature=0.0)['responce'].strip()
        print(f'[шаг {step}] LLM ответила: {raw[:200]}')
        try: 
            call = json.loads(raw)
            tool_name, arg = call['tool'], call.get('arg', '')
            result = TOOLS[tool_name](arg)
            memory.append(f'Ассистент вызвал {tool_name}({arg}) -> {result}')
        except (json.JSONDecodeError, KeyError, TypeError):
            return raw
    return 'Не удалось получить овтет за отведенное число шагов'


if __name__ == "__main__":
    print('Q: Сколько будет 123 * 456?')
    print(f'A: {run_agent('Сколько будет 123 * 456?')}')
    print()
    print('Q: Привет!')
    print(f'А: {run_agent("Привет!")}')