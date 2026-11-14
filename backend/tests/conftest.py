import os

# Тесты не ходят во внешнюю LLM, даже если в backend/.env включён GENERATOR=llm
# (переменная окружения важнее .env в pydantic-settings).
os.environ["GENERATOR"] = "extractive"
