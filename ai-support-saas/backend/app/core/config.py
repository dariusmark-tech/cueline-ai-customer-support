from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    OPENAI_API_KEY: str = ""
    DATABASE_URL: str = "sqlite:///./data/app.db"
    ENVIRONMENT: str = "development"

    class Config:
        env_file = ".env"


settings = Settings()

# True when no OpenAI key is configured -> we use the local fake
# embedding + canned-answer engine so the whole pipeline is testable
# for free, with zero external accounts.
OFFLINE_MODE = settings.OPENAI_API_KEY.strip() == ""
