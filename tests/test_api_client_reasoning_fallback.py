import requests

from eqbench.core import api_client


def _response(status_code: int, body: str) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response._content = body.encode()
    response.reason = "Bad Request" if status_code == 400 else "OK"
    return response


def test_openrouter_mandatory_reasoning_is_remembered(monkeypatch):
    model = "meta/muse-spark-1.1"
    api_client._OPENROUTER_REASONING_REQUIRED.discard(model)
    responses = [
        _response(
            400,
            '{"error":{"message":"Reasoning is mandatory for this endpoint and cannot be disabled."}}',
        ),
        _response(200, '{"choices":[{"message":{"content":"first"}}]}'),
        _response(200, '{"choices":[{"message":{"content":"second"}}]}'),
    ]
    payloads = []

    def fake_post(*args, **kwargs):
        payloads.append(dict(kwargs["json"]))
        return responses.pop(0)

    monkeypatch.setattr(api_client.requests, "post", fake_post)
    request = {
        "model": model,
        "messages": [{"role": "user", "content": "hello"}],
        "api_key": "test-key",
        "base_url": "https://openrouter.ai/api/v1",
        "max_retries": 2,
    }

    assert api_client.get_completion(**request) == "first"
    assert api_client.get_completion(**request) == "second"
    assert payloads[0]["reasoning"] == {"enabled": False}
    assert payloads[1]["reasoning"] == {"enabled": True}
    assert payloads[2]["reasoning"] == {"enabled": True}

    api_client._OPENROUTER_REASONING_REQUIRED.discard(model)


def test_explicit_reasoning_effort_overrides_model_default(monkeypatch):
    payloads = []

    def fake_post(*args, **kwargs):
        payloads.append(dict(kwargs["json"]))
        return _response(200, '{"choices":[{"message":{"content":"done"}}]}')

    monkeypatch.setattr(api_client.requests, "post", fake_post)
    result = api_client.get_completion(
        model="google/gemini-3.1-pro-preview",
        messages=[{"role": "user", "content": "hello"}],
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        reasoning_effort="high",
    )

    assert result == "done"
    assert payloads[0]["reasoning"] == {"effort": "high"}


def test_provider_default_reasoning_omits_override(monkeypatch):
    payloads = []

    def fake_post(*args, **kwargs):
        payloads.append(dict(kwargs["json"]))
        return _response(200, '{"choices":[{"message":{"content":"done"}}]}')

    monkeypatch.setattr(api_client.requests, "post", fake_post)
    result = api_client.get_completion(
        model="google/gemini-3.1-pro-preview",
        messages=[{"role": "user", "content": "hello"}],
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        reasoning_effort="default",
    )

    assert result == "done"
    assert "reasoning" not in payloads[0]
    assert "reasoning_effort" not in payloads[0]


def test_direct_gemini_uses_openai_reasoning_effort_field(monkeypatch):
    payloads = []

    def fake_post(*args, **kwargs):
        payloads.append(dict(kwargs["json"]))
        return _response(200, '{"choices":[{"message":{"content":"done"}}]}')

    monkeypatch.setattr(api_client.requests, "post", fake_post)
    result = api_client.get_completion(
        model="models/gemini-3.1-pro-preview",
        messages=[{"role": "user", "content": "hello"}],
        api_key="test-key",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        backend="custom",
        reasoning_effort="high",
    )

    assert result == "done"
    assert payloads[0]["reasoning_effort"] == "high"
    assert "reasoning" not in payloads[0]


def test_direct_gemini_default_reasoning_omits_override(monkeypatch):
    payloads = []

    def fake_post(*args, **kwargs):
        payloads.append(dict(kwargs["json"]))
        return _response(200, '{"choices":[{"message":{"content":"done"}}]}')

    monkeypatch.setattr(api_client.requests, "post", fake_post)
    result = api_client.get_completion(
        model="models/gemini-3.1-pro-preview",
        messages=[{"role": "user", "content": "hello"}],
        api_key="test-key",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        backend="custom",
        reasoning_effort="default",
    )

    assert result == "done"
    assert "reasoning_effort" not in payloads[0]
    assert "reasoning" not in payloads[0]
