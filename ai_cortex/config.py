import os
import yaml

CONFIG_DIR = os.path.expanduser("~/.ai-cortex")
CONFIG_FILE = os.path.join(CONFIG_DIR, "config.yaml")

DEFAULTS = {
    "provider": "ollama",
    "model": "qwen3.5:9b",
    "host": "http://localhost:11434",
    "api_key": None,
    "max_tokens": 8192,
}


def load_config() -> dict:
    config = dict(DEFAULTS)
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE) as f:
            user_config = yaml.safe_load(f) or {}
        config.update(user_config)
    return config


def resolve_api_key(config: dict) -> str | None:
    if config.get("api_key"):
        return config["api_key"]
    provider_env = "ANTHROPIC_API_KEY" if str(config.get("provider")).lower() == "anthropic" else "OPENAI_API_KEY"
    return os.environ.get("AI_CORTEX_API_KEY") or os.environ.get(provider_env)


def create_default_config():
    os.makedirs(CONFIG_DIR, exist_ok=True)
    if not os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "w") as f:
            yaml.dump(DEFAULTS, f, default_flow_style=False, sort_keys=False)
