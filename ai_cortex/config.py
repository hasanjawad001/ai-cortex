import os
import yaml

CONFIG_DIR = os.path.expanduser("~/.ai-cortex")
CONFIG_FILE = os.path.join(CONFIG_DIR, "config.yaml")

DEFAULTS = {
    "model": "qwen3.5:9b",
    "host": "http://localhost:11434",
}


def load_config() -> dict:
    config = dict(DEFAULTS)
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE) as f:
            user_config = yaml.safe_load(f) or {}
        config.update(user_config)
    return config


def create_default_config():
    os.makedirs(CONFIG_DIR, exist_ok=True)
    if not os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "w") as f:
            yaml.dump(DEFAULTS, f, default_flow_style=False)
