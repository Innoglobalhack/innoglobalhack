import json

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Настройки из переменных окружения (или backend/.env)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # extractive — черновик из фраз исходника (без LLM); llm — генерация через OpenAI-совместимый API
    generator: str = "extractive"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_s: float = 60.0
    # gpt-oss: low | medium | high; пусто — не передавать
    llm_reasoning_effort: str = "low"
    # Qwen3: отключить рассуждения (chat_template_kwargs.enable_thinking=false)
    llm_disable_thinking: bool = False
    # сколько символов исходника класть в промпт; для моделей с коротким контекстом — меньше
    llm_max_source_chars: int = 6000

    # rules — правила; model — дообученный энкодер из model_dir (экспорт ml/src/export.py)
    classifier: str = "model"
    model_dir: str = "models/rumodernbert-v4"

    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:8080"]

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_origins(cls, v):
        if isinstance(v, str):
            s = v.strip()
            if s.startswith("["):
                return json.loads(s)
            return [x.strip() for x in s.split(",") if x.strip()]
        return v


settings = Settings()
