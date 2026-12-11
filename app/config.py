from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


class Settings(BaseSettings):
    elevenlabs_api_key: str = Field(default="", alias="ELEVENLABS_API_KEY")
    elevenlabs_model_id: str = Field(default="eleven_multilingual_v2", alias="ELEVENLABS_MODEL_ID")
    indextts2_server_url: str = Field(default="", alias="INDEXTTS2_SERVER_URL")
    voxcpm_server_url: str = Field(default="", alias="VOXCPM_SERVER_URL")
    pingshu_llm_api_key: str = Field(default="", alias="PINGSHU_LLM_API_KEY")
    pingshu_llm_base_url: str = Field(default="https://api.openai.com/v1", alias="PINGSHU_LLM_BASE_URL")
    pingshu_llm_model: str = Field(default="", alias="PINGSHU_LLM_MODEL")
    pingshu_llm_timeout: float = Field(default=120.0, alias="PINGSHU_LLM_TIMEOUT")
    workspace_dir: str = Field(default="workspace", alias="WORKSPACE_DIR")
    default_max_chars: int = Field(default=2200, alias="DEFAULT_MAX_CHARS")

    model_config = SettingsConfigDict(extra="ignore")

    @property
    def workspace_path(self) -> Path:
        path = Path(self.workspace_dir)
        if not path.is_absolute():
            path = ROOT_DIR / path
        return path


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.workspace_path.mkdir(parents=True, exist_ok=True)
    (settings.workspace_path / "jobs").mkdir(parents=True, exist_ok=True)
    return settings
