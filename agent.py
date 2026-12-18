import json
import ast
import operator

from ollama_client import generate
from rag_index import search as rag_search

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f'Недопустимое выражение: {ast.dump(node)}')


def calc(expression: str):
    """Считает арифметическое выражение безопасно (без eval)."""
    try:
        tree = ast.parse(expression, mode='eval')
        return str(_safe_eval(tree))
    except Exception as e:
        return f'Ошибка вычисления: {e}'

def search(query: str, k: int = 3) -> list[str]:
    """Ищет в документе top-k чанков, ближайших к запросу."""
    return rag_search(query, k=k)


TOOLS = {
    'calc': calc,
    'search': search
}


TOOLS = {
    'calc': calc,
    'search': search
}

SYSTEM_PROMPT = (
    'Ты — ассистент с инструментами. Доступны два инструмента:\n'
    '1) calc(expression) — вычисляет арифметическое выражение. '
    'Формат ответа СТРОГО JSON: {"tool": "calc", "arg": "2+2"}.\n'
    '2) search(query) — ищет информацию в базе знаний (RAG). '
    'Формат ответа СТРОГО JSON: {"tool": "search", "arg": "Что такое GIGO?"}.\n'
    'Если в диалоге уже есть строка "Ассистент вызвал ... -> ..." — '
    'НЕ вызывай инструмент снова, дай финальный ответ текстом.\n'
    'Если инструмент не нужен — ответь обычным текстом.'
)

def run_agent(user_message: str, max_steps=5):
    memory = [f'Пользователь: {user_message}']
    for step in range(max_steps):
        prompt = (SYSTEM_PROMPT +
                  '\n\n' + '\n'.join(memory) +
                  '\n Ассистент: ')
        raw = generate(prompt, temperature=0.0)['response'].strip()
        print(f'[шаг {step}] LLM ответила: {raw[:200]}')
        try:
            call = json.loads(raw)
            tool_name, arg = call['tool'], call.get('arg', '')
            if tool_name not in TOOLS:
                return raw, step + 1
            result = TOOLS[tool_name](arg)
            if isinstance(result, list):
                result_str = '\n\n'.join(result)
            else:
                result_str = result
            memory.append(f'Ассистент вызвал {tool_name}({arg}) -> {result_str}')
        except (json.JSONDecodeError, KeyError, TypeError):
            return raw, step + 1
    return 'Не удалось получить ответ за отведенное число шагов', max_steps


if __name__ == "__main__":
    print('Q: Сколько будет 123 * 456?')
    print(f"A: {run_agent('Сколько будет 123 * 456?')}")
    print()
    print('Q: Привет!')
    print(f'А: {run_agent("Привет!")}')