import os
import yaml

CONFIG_DIR = os.path.expanduser("~/.ai-cortex")
CONFIG_FILE = os.path.join(CONFIG_DIR, "config.yaml")
CONFIG_KEYS = ("provider", "model", "host", "api_key", "max_tokens", "context_window", "max_sessions", "max_turns", "bash_timeout",
               "web_search", "exa_api_key", "learning", "learning_local_max_tokens",
               "learning_global_max_tokens")

DEFAULTS = {
    "provider": "ollama",
    "model": "qwen3.5:9b",
    "host": "http://localhost:11434",
    "api_key": None,
    "max_tokens": 8192,
    "context_window": None,
    "max_sessions": 50,
    "max_turns": 50,
    "bash_timeout": 300,
    "web_search": True,
    "exa_api_key": None,
    "learning": True,
    "learning_local_max_tokens": 1000,
    "learning_global_max_tokens": 5000,
}


def config_exists() -> bool:
    return os.path.exists(CONFIG_FILE)


def load_config() -> dict:
    config = dict(DEFAULTS)
    if config_exists():
        with open(CONFIG_FILE) as f:
            user_config = yaml.safe_load(f) or {}
        config.update(user_config)
    return config


def save_config(config: dict):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    data = {key: config.get(key, DEFAULTS[key]) for key in CONFIG_KEYS}
    with open(CONFIG_FILE, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)
    if data.get("api_key"):
        os.chmod(CONFIG_FILE, 0o600)


def resolve_api_key(config: dict) -> str | None:
    if config.get("api_key"):
        return config["api_key"]
    provider_env = "ANTHROPIC_API_KEY" if str(config.get("provider")).lower() == "anthropic" else "OPENAI_API_KEY"
    return os.environ.get("AI_CORTEX_API_KEY") or os.environ.get(provider_env)
