import pytest

from config.settings import ConfigurationError, load_settings

ENV_VARS = ["LLM_PROVIDER", "LLM_MODEL", "LLM_API_KEY", "DATABASE_PATH"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_defaults_to_mock_provider_with_no_env():
    settings = load_settings(env_file=None)
    assert settings.llm_provider == "mock"
    assert settings.database_path == "./data/companion.db"


def test_anthropic_provider_without_api_key_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5")
    with pytest.raises(ConfigurationError):
        load_settings(env_file=None)


def test_anthropic_provider_with_api_key_succeeds(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5")
    monkeypatch.setenv("LLM_API_KEY", "sk-test-key")
    settings = load_settings(env_file=None)
    assert settings.llm_provider == "anthropic"
    assert settings.llm_model == "claude-sonnet-5"
    assert settings.llm_api_key == "sk-test-key"


def test_invalid_provider_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "not-a-real-provider")
    with pytest.raises(ConfigurationError):
        load_settings(env_file=None)


def test_custom_database_path_is_respected(monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", "/tmp/custom/companion.db")
    settings = load_settings(env_file=None)
    assert settings.database_path == "/tmp/custom/companion.db"


def test_loads_from_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=mock\nLLM_MODEL=demo-model\nDATABASE_PATH=./data/from_file.db\n"
    )
    settings = load_settings(env_file=str(env_file))
    assert settings.llm_provider == "mock"
    assert settings.llm_model == "demo-model"
    assert settings.database_path == "./data/from_file.db"
