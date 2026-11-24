"""Gemini gateway 自定义 provider 测试。

重点验证 OpenAI 风格 messages -> Gemini ``contents`` 的转换，以及原生响应
（thought part / usageMetadata）不会因为过了 litellm 的 chat 结构而丢失。
"""

import json

import litellm
import pytest

from llmaccess import ModelConfig, ModelFactory
from llmaccess.providers.gemini_gateway import (
    build_request_body,
    messages_to_gemini,
)

from . import fixtures as fx


# --- messages 转换 ----------------------------------------------------------


def test_system_message_becomes_system_instruction():
    contents, system = messages_to_gemini(
        [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hi"},
        ]
    )
    assert system == {"parts": [{"text": "be terse"}]}
    assert contents == [{"role": "user", "parts": [{"text": "hi"}]}]


def test_assistant_role_becomes_model():
    contents, _ = messages_to_gemini(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "bye"},
        ]
    )
    assert [c["role"] for c in contents] == ["user", "model", "user"]


def test_consecutive_same_role_merged():
    """Gemini 要求 user/model 交替，连续同角色必须合并。"""
    contents, _ = messages_to_gemini(
        [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
    )
    assert len(contents) == 1
    assert contents[0]["parts"] == [{"text": "a"}, {"text": "b"}]


def test_multiple_system_messages_merged():
    _, system = messages_to_gemini(
        [
            {"role": "system", "content": "rule 1"},
            {"role": "system", "content": "rule 2"},
            {"role": "user", "content": "hi"},
        ]
    )
    assert system == {"parts": [{"text": "rule 1"}, {"text": "rule 2"}]}


def test_no_system_message_yields_none():
    contents, system = messages_to_gemini([{"role": "user", "content": "hi"}])
    assert system is None
    assert contents


def test_legacy_gemini_native_parts_passthrough():
    """历史调用方直接传 parts 的写法仍然要能工作。"""
    contents, _ = messages_to_gemini([{"role": "user", "parts": [{"text": "native"}]}])
    assert contents == [{"role": "user", "parts": [{"text": "native"}]}]


def test_system_message_in_parts_form_not_dropped():
    """parts 形式的 system 也要进 systemInstruction。

    回归测试：早先的实现只在 content 分支处理 system，parts 形式的 system
    两边都接不住，会被静默丢弃。
    """
    contents, system = messages_to_gemini(
        [
            {"role": "system", "parts": [{"text": "be terse"}]},
            {"role": "user", "parts": [{"text": "hi"}]},
        ]
    )
    assert system == {"parts": [{"text": "be terse"}]}
    assert contents == [{"role": "user", "parts": [{"text": "hi"}]}]


def test_parts_form_also_merges_consecutive_roles():
    """parts 形式同样要合并连续同角色，否则 Gemini 会拒绝。"""
    contents, _ = messages_to_gemini(
        [
            {"role": "user", "parts": [{"text": "a"}]},
            {"role": "user", "parts": [{"text": "b"}]},
        ]
    )
    assert contents == [{"role": "user", "parts": [{"text": "a"}, {"text": "b"}]}]


def test_parts_form_multi_turn_roles_mapped():
    contents, _ = messages_to_gemini(
        [
            {"role": "user", "parts": [{"text": "a"}]},
            {"role": "assistant", "parts": [{"text": "b"}]},
            {"role": "user", "parts": [{"text": "c"}]},
        ]
    )
    assert [c["role"] for c in contents] == ["user", "model", "user"]


def test_caller_parts_list_not_mutated():
    """合并逻辑不能就地改调用方传进来的 list。"""
    original = [{"text": "a"}]
    messages_to_gemini(
        [{"role": "user", "parts": original}, {"role": "user", "content": "b"}]
    )
    assert original == [{"text": "a"}]


def test_mixed_content_and_parts_styles():
    contents, system = messages_to_gemini(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "parts": [{"text": "a"}]},
            {"role": "assistant", "content": "b"},
        ]
    )
    assert system == {"parts": [{"text": "sys"}]}
    assert [c["role"] for c in contents] == ["user", "model"]


def test_multimodal_content_blocks():
    contents, _ = messages_to_gemini(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "http://img/1.png"}},
                ],
            }
        ]
    )
    parts = contents[0]["parts"]
    assert parts[0] == {"text": "describe"}
    assert parts[1] == {"fileData": {"fileUri": "http://img/1.png"}}


def test_empty_content_skipped():
    contents, _ = messages_to_gemini(
        [{"role": "user", "content": ""}, {"role": "user", "content": "real"}]
    )
    assert contents == [{"role": "user", "parts": [{"text": "real"}]}]


# --- request body -----------------------------------------------------------


def test_body_maps_openai_params_to_generation_config():
    body = build_request_body(
        "Gemini-3.1",
        [{"role": "user", "content": "hi"}],
        {"temperature": 0.7, "top_p": 0.9, "max_tokens": 100},
    )
    gc = body["generationConfig"]
    assert gc["temperature"] == 0.7
    assert gc["topP"] == 0.9
    assert gc["maxOutputTokens"] == 100


def test_body_preserves_thinking_config():
    body = build_request_body(
        "Gemini-3.1",
        [{"role": "user", "content": "hi"}],
        {"generation_config": {"thinkingConfig": {"includeThoughts": True}}},
    )
    assert body["generationConfig"]["thinkingConfig"] == {"includeThoughts": True}


def test_body_drops_transport_params():
    """stream / num_retries 之类由 provider 自己处理，不能进 body。"""
    body = build_request_body(
        "Gemini-3.1",
        [{"role": "user", "content": "hi"}],
        {"stream": False, "num_retries": 3, "timeout": 30, "api_key": "sk-x"},
    )
    for key in ("stream", "num_retries", "timeout", "api_key"):
        assert key not in body


def test_body_merges_extra_body():
    body = build_request_body(
        "Gemini-3.1",
        [{"role": "user", "content": "hi"}],
        {"extra_body": {"safetySettings": [{"category": "X"}]}},
    )
    assert body["safetySettings"] == [{"category": "X"}]


# --- 端到端（mock HTTP）-----------------------------------------------------


class FakeHTTPResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


@pytest.fixture
def gemini_model():
    return ModelFactory.from_config(
        ModelConfig(
            alias="gemini3",
            model="Gemini-3.1-Pro",
            provider="gemini_gateway",
            protocol="gemini_native",
            api_base="http://gw/v1/responses",
            api_key="sk-test",
        )
    )


def _patch_http(monkeypatch, payload, status_code=200):
    """拦住 provider 实际发出的 HTTP 请求，返回预置 payload。"""
    captured = {}

    def fake_post(self, url, json=None, headers=None, timeout=None, **kwargs):
        captured["url"] = url
        captured["body"] = json
        captured["headers"] = headers
        return FakeHTTPResponse(payload, status_code)

    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    monkeypatch.setattr(HTTPHandler, "post", fake_post)
    return captured


def test_generate_preserves_thought_and_usage_metadata(monkeypatch, gemini_model):
    """走完 litellm 后仍要拿到 Gemini 原生语义。

    litellm 的 CustomLLM 必须返回 chat 结构，那样会丢掉 thought part 和
    usageMetadata，所以原生 payload 通过 hidden params 带出来。
    """
    _patch_http(monkeypatch, fx.GEMINI_RESPONSE)

    result = gemini_model.generate([{"role": "user", "content": "2+2?"}])

    assert result.text == "4"
    assert "Cognitive Flow" in result.reasoning
    assert result.finish_reason == "STOP"
    assert result.usage.reasoning_tokens == 87
    assert result.usage.total_tokens == 92
    assert result.metadata["protocol"] == "gemini_native"
    assert result.metadata["thought_signatures"]


def test_request_hits_responses_endpoint_with_contents(monkeypatch, gemini_model):
    captured = _patch_http(monkeypatch, fx.GEMINI_RESPONSE)

    gemini_model.generate(
        [{"role": "system", "content": "be terse"}, {"role": "user", "content": "hi"}]
    )

    assert captured["url"] == "http://gw/v1/responses"
    assert "contents" in captured["body"]
    assert captured["body"]["systemInstruction"] == {"parts": [{"text": "be terse"}]}
    assert captured["headers"]["Authorization"] == "Bearer sk-test"


def test_api_base_without_responses_suffix_gets_it_appended(monkeypatch):
    model = ModelFactory.from_config(
        ModelConfig(
            alias="g",
            model="G",
            provider="gemini_gateway",
            protocol="gemini_native",
            api_base="http://gw/v1",
            api_key="sk",
        )
    )
    captured = _patch_http(monkeypatch, fx.GEMINI_RESPONSE)
    model.generate([{"role": "user", "content": "hi"}])
    assert captured["url"] == "http://gw/v1/responses"


@pytest.mark.parametrize(
    "status_code,expected_name",
    [
        (429, "ModelRateLimitError"),
        (401, "ModelAuthenticationError"),
        (400, "ModelBadRequestError"),
        (503, "ModelProviderError"),
    ],
)
def test_http_errors_mapped_to_unified_exceptions(
    monkeypatch, gemini_model, status_code, expected_name
):
    _patch_http(monkeypatch, {"error": {"message": "nope"}}, status_code=status_code)

    with pytest.raises(Exception) as exc_info:
        gemini_model.generate([{"role": "user", "content": "hi"}])
    assert type(exc_info.value).__name__ == expected_name


def test_provider_registered_once():
    from llmaccess.providers import gemini_gateway

    gemini_gateway.register()
    gemini_gateway.register()
    matches = [
        entry
        for entry in litellm.custom_provider_map
        if isinstance(entry, dict) and entry.get("provider") == "gemini_gateway"
    ]
    assert len(matches) == 1
