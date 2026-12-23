import os

import pytest

import ai_cortex.config as config
from ai_cortex.setup_wizard import detect_server, normalize_url, run_setup
from conftest import ollama_running

JSON = "application/json"


def vllm(method, path, headers, body):
    if path == "/v1/models":
        return 200, {"object": "list", "data": [{"id": "big-model", "object": "model", "max_model_len": 1048576}]}, JSON
    return 404, {"detail": "Not Found"}, JSON


def vllm_with_key(method, path, headers, body):
    if headers.get("Authorization") != "Bearer sk-good":
        return 401, {"error": {"message": "bad key"}}, JSON
    return vllm(method, path, headers, body)


def anthropic_with_models(method, path, headers, body):
    if path == "/v1/models":
        return 200, {"data": [{"id": "chat-model", "type": "model"}], "has_more": False}, JSON
    return 404, {"type": "error", "error": {"type": "not_found_error"}}, JSON


def anthropic_messages_only(method, path, headers, body):
    if path == "/v1/messages":
        return 400, {"type": "error", "error": {"type": "invalid_request_error", "message": "unknown model"}}, JSON
    return 404, b"not found", "text/plain"


def html_site(method, path, headers, body):
    return 200, b"<html>hello</html>", "text/html"


def fake_ollama(method, path, headers, body):
    if path == "/api/tags":
        return 200, {"models": [{"name": "chat:7b", "size": 4_000_000_000}, {"name": "embed:1b", "size": 500_000_000}]}, JSON
    if path == "/api/show":
        caps = ["completion", "tools"] if b"chat:7b" in body else ["embedding"]
        return 200, {"capabilities": caps}, JSON
    return 404, b"", "text/plain"


def test_normalize_url():
    assert normalize_url(" localhost:11434/ ") == "http://localhost:11434"
    assert normalize_url("https://h/v1") == "https://h/v1"


def test_detect_ollama_with_tool_flags(fake_server):
    url = fake_server(fake_ollama)
    found = detect_server(url + "/v1/")
    assert (found.status, found.provider, found.host) == ("ok", "ollama", url)
    assert [(m.id, m.supports_tools, m.note) for m in found.models] == [("chat:7b", True, "4.0 GB"), ("embed:1b", False, "0.5 GB")]


def test_detect_openai_compatible(fake_server):
    url = fake_server(vllm)
    found = detect_server(url)
    assert (found.status, found.provider, found.host) == ("ok", "openai", url + "/v1")
    assert [(m.id, m.note) for m in found.models] == [("big-model", "context 1,048,576")]
    assert detect_server(url + "/v1").host == url + "/v1"


def test_detect_key_required(fake_server):
    url = fake_server(vllm_with_key)
    assert detect_server(url).status == "auth"
    assert detect_server(url, "sk-bad").status == "auth"
    assert detect_server(url, "sk-good").provider == "openai"


def test_detect_anthropic_two_ways(fake_server):
    url = fake_server(anthropic_with_models)
    found = detect_server(url)
    assert (found.provider, found.host, [m.id for m in found.models]) == ("anthropic", url, ["chat-model"])
    assert detect_server(fake_server(anthropic_messages_only)).provider == "anthropic"


def test_detect_unknown_and_unreachable(fake_server):
    assert detect_server(fake_server(html_site)).status == "unknown"
    assert detect_server("http://127.0.0.1:9").status == "unreachable"


@pytest.mark.skipif(not ollama_running(), reason="no local Ollama")
def test_detect_real_local_ollama():
    found = detect_server("http://localhost:11434")
    assert found.provider == "ollama" and found.models


def wizard(quiet_console, answers, secrets=(), tester=None, current=None):
    answers, secrets = list(answers), list(secrets)

    def ask(label, default=""):
        value = answers.pop(0) if answers else ""
        if value == "^C":
            raise KeyboardInterrupt
        return value or default

    return run_setup(current or dict(config.DEFAULTS), ask, lambda label: secrets.pop(0) if secrets else "",
                     quiet_console, tester or (lambda *args: None))


def test_wizard_defaults_pick_first_model(fake_server, quiet_console, isolated_config):
    url = fake_server(fake_ollama)
    result = wizard(quiet_console, [url, ""])
    assert (result["provider"], result["host"], result["model"]) == ("ollama", url, "chat:7b")
    assert config.load_config()["model"] == "chat:7b"


def test_wizard_warns_about_model_without_tools(fake_server, quiet_console):
    url = fake_server(fake_ollama)
    assert wizard(quiet_console, [url, "2", "n", "1"])["model"] == "chat:7b"
    assert wizard(quiet_console, [url, "2", "y"])["model"] == "embed:1b"


def test_wizard_retries_unreachable_then_succeeds(fake_server, quiet_console):
    url = fake_server(vllm)
    result = wizard(quiet_console, ["http://127.0.0.1:9", url, "1"])
    assert (result["provider"], result["model"]) == ("openai", "big-model")


def test_wizard_api_key_retry_and_private_file(fake_server, quiet_console, isolated_config):
    url = fake_server(vllm_with_key)
    result = wizard(quiet_console, [url, "1"], secrets=["sk-bad", "sk-good"])
    assert result["api_key"] == "sk-good"
    assert oct(os.stat(isolated_config).st_mode & 0o777) == "0o600"


def test_wizard_unknown_server_asks_provider(fake_server, quiet_console):
    url = fake_server(html_site)
    result = wizard(quiet_console, [url, "3", "my-model"])
    assert (result["provider"], result["model"], result["host"]) == ("anthropic", "my-model", url)


def test_wizard_bad_choice_then_name(fake_server, quiet_console):
    assert wizard(quiet_console, [fake_server(vllm), "7", "big-model"])["model"] == "big-model"


def test_wizard_failed_test_choices(fake_server, quiet_console, isolated_config):
    url = fake_server(vllm)

    def boom(*args):
        raise RuntimeError("model not loaded")

    assert wizard(quiet_console, [url, "1", "q"], tester=boom) is None
    assert not os.path.exists(isolated_config)
    assert wizard(quiet_console, [url, "1", "s"], tester=boom)["model"] == "big-model"
    attempts = []

    def flaky(*args):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("first try fails")

    assert wizard(quiet_console, [url, "1", "r", url, "1"], tester=flaky)["model"] == "big-model"
    assert len(attempts) == 2


def test_wizard_ctrl_c_saves_nothing(quiet_console, isolated_config):
    assert wizard(quiet_console, ["^C"]) is None
    assert not os.path.exists(isolated_config)


def test_wizard_rerun_keeps_other_settings(fake_server, quiet_console):
    current = {**config.DEFAULTS, "model": "big-model", "max_tokens": 4096, "context_window": 16384}
    result = wizard(quiet_console, [fake_server(vllm), ""], current=current)
    assert (result["model"], result["max_tokens"], result["context_window"]) == ("big-model", 4096, 16384)


def test_config_round_trip_ignores_unknown_keys(isolated_config):
    config.save_config({**config.DEFAULTS, "model": "m", "junk": 1})
    loaded = config.load_config()
    assert loaded["model"] == "m" and "junk" not in open(isolated_config).read()
