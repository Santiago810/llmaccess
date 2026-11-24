"""Provider Response -> 统一 ModelResponse 的转换测试。

覆盖需求 24.1-24.5：OpenAI Chat / OpenAI Responses / Anthropic / Gemini / vLLM。
"""

import pytest

from llmaccess import (
    ModelAuthenticationError,
    ModelBadRequestError,
    ModelProviderError,
    ModelRateLimitError,
    ModelResponseError,
)
from llmaccess.normalizer import (
    AnthropicNormalizer,
    ChatNormalizer,
    GeminiNormalizer,
    ResponsesNormalizer,
    detect_normalizer,
    resolve_normalizer,
)
from llmaccess.normalizer.base import extract_think

from . import fixtures as fx


# --- 24.1 OpenAI Chat -------------------------------------------------------


def test_chat_text_usage_finish_reason():
    result = ChatNormalizer().normalize(fx.CHAT_RESPONSE)

    assert result.text == "4"
    assert result.finish_reason == "stop"
    assert result.id == "68e0b4fa13194027b88f25f1ccea643f"
    assert result.model == "qwen35-397b-a17b"

    # prompt_tokens -> input_tokens, completion_tokens -> output_tokens
    assert result.usage.input_tokens == 16
    assert result.usage.output_tokens == 156
    assert result.usage.total_tokens == 172
    assert result.usage.reasoning_tokens == 152
    # provider 没提供的字段不能伪造
    assert result.usage.cached_input_tokens is None


def test_chat_reasoning_content_field():
    result = ChatNormalizer().normalize(fx.CHAT_RESPONSE)
    assert result.reasoning is not None
    assert "Calculate 2+2" in result.reasoning
    # 思考内容不能混进正文
    assert "Thinking Process" not in result.text


def test_chat_raw_response_and_metadata_preserved():
    result = ChatNormalizer().normalize(
        fx.CHAT_RESPONSE, context={"provider": "openai", "model": "Qwen3.5"}
    )
    assert result.raw_response is fx.CHAT_RESPONSE
    assert result.metadata["provider"] == "openai"
    assert result.metadata["protocol"] == "chat"


def test_chat_tool_calls():
    result = ChatNormalizer().normalize(fx.CHAT_TOOL_CALL_RESPONSE)
    assert result.finish_reason == "tool_calls"
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["function"]["name"] == "get_weather"
    assert result.text == ""


def test_chat_without_choices_raises():
    with pytest.raises(ModelResponseError):
        ChatNormalizer().normalize({"id": "x", "choices": []})


# --- 24.2 OpenAI Responses --------------------------------------------------


def test_responses_output_text_usage():
    result = ResponsesNormalizer().normalize(fx.RESPONSES_RESPONSE)

    assert result.text == "pong"
    assert result.output_text == "pong"
    assert result.finish_reason == "completed"
    assert result.model == "gpt-5.5"

    assert result.usage.input_tokens == 8
    assert result.usage.output_tokens == 5
    assert result.usage.total_tokens == 13
    assert result.usage.cached_input_tokens == 2


def test_responses_reasoning_item():
    result = ResponsesNormalizer().normalize(fx.RESPONSES_WITH_REASONING)

    assert result.text == "4"
    assert result.reasoning == "Consider 2+2."
    assert result.usage.reasoning_tokens == 96
    # output 里 reasoning 和 text 各占一项
    assert [item.type for item in result.output] == ["reasoning", "text"]


def test_responses_metadata_has_status():
    result = ResponsesNormalizer().normalize(fx.RESPONSES_RESPONSE)
    assert result.metadata["status"] == "completed"
    assert result.metadata["protocol"] == "responses"


# --- 24.3 Anthropic --------------------------------------------------------


def test_anthropic_text_thinking_usage():
    result = AnthropicNormalizer().normalize(fx.ANTHROPIC_RESPONSE)

    assert result.text == "Hello!"
    assert result.reasoning == "The user asks for a greeting."
    assert result.finish_reason == "end_turn"
    assert result.id == "msg_01XYZ"

    assert result.usage.input_tokens == 25
    assert result.usage.output_tokens == 8
    assert result.usage.cached_input_tokens == 10
    # Anthropic 不上报 thinking token，不能编造
    assert result.usage.reasoning_tokens is None
    # total 由 input+output 推出
    assert result.usage.total_tokens == 33


# --- 24.4 Gemini -----------------------------------------------------------


def test_gemini_splits_thought_parts():
    result = GeminiNormalizer().normalize(fx.GEMINI_RESPONSE)

    assert result.text == "4"
    assert result.reasoning is not None
    assert "Cognitive Flow" in result.reasoning
    assert result.finish_reason == "STOP"
    assert result.id == "gB6maoCOM7qh7PkPw4KKsQc"
    assert result.model == "gemini-3.1-pro-preview"


def test_gemini_usage_metadata_camel_case():
    result = GeminiNormalizer().normalize(fx.GEMINI_RESPONSE)

    assert result.usage.input_tokens == 4
    assert result.usage.output_tokens == 1
    assert result.usage.total_tokens == 92
    assert result.usage.reasoning_tokens == 87


def test_gemini_keeps_provider_specific_metadata():
    result = GeminiNormalizer().normalize(fx.GEMINI_RESPONSE)
    # thoughtSignature 是 provider-specific 信息，不该丢
    assert result.metadata["thought_signatures"]
    assert result.metadata["model_version"] == "gemini-3.1-pro-preview"
    assert result.raw_response is fx.GEMINI_RESPONSE


def test_gemini_blocked_prompt_raises_bad_request():
    with pytest.raises(ModelBadRequestError) as exc_info:
        GeminiNormalizer().normalize(fx.GEMINI_BLOCKED_RESPONSE)
    assert "SAFETY" in str(exc_info.value)


# --- 24.5 vLLM -------------------------------------------------------------


def test_vllm_inline_think_tags_split():
    result = ChatNormalizer().normalize(fx.VLLM_RESPONSE)

    assert result.text == "Chaussures rouges"
    assert result.reasoning == "user wants a translation"
    assert result.usage.input_tokens == 12
    assert result.usage.output_tokens == 9
    # vLLM 不返回 reasoning token 明细
    assert result.usage.reasoning_tokens is None


@pytest.mark.parametrize(
    "text,expected_reasoning,expected_text",
    [
        ("<think>abc</think>hello", "abc", "hello"),
        ("no tags here", None, "no tags here"),
        # 只有结束标签（开头被截断）
        ("truncated start</think>answer", "truncated start", "answer"),
        ("", None, ""),
        (None, None, ""),
    ],
)
def test_extract_think_variants(text, expected_reasoning, expected_text):
    reasoning, cleaned = extract_think(text)
    assert reasoning == expected_reasoning
    assert cleaned == expected_text


# --- 结构探测 --------------------------------------------------------------


@pytest.mark.parametrize(
    "payload,expected",
    [
        (fx.CHAT_RESPONSE, ChatNormalizer),
        (fx.RESPONSES_RESPONSE, ResponsesNormalizer),
        (fx.GEMINI_RESPONSE, GeminiNormalizer),
        (fx.ANTHROPIC_RESPONSE, AnthropicNormalizer),
    ],
)
def test_detect_normalizer_by_structure(payload, expected):
    assert isinstance(detect_normalizer(payload), expected)


def test_resolve_prefers_actual_structure_over_protocol():
    """litellm 会把 Anthropic 响应转成 chat 结构返回。

    此时即使配置写的是 protocol=messages，也必须按 chat 结构解析。
    """
    normalizer = resolve_normalizer(fx.CHAT_RESPONSE, protocol="messages")
    assert isinstance(normalizer, ChatNormalizer)

    result = normalizer.normalize(fx.CHAT_RESPONSE)
    assert result.text == "4"


# --- 网关把错误包在 200 里 -------------------------------------------------


@pytest.mark.parametrize(
    "payload,expected_exc",
    [
        (fx.GATEWAY_RATE_LIMIT, ModelRateLimitError),
        (fx.GATEWAY_BAD_REQUEST, ModelBadRequestError),
        (fx.GATEWAY_AUTH_ERROR, ModelAuthenticationError),
        (fx.GATEWAY_SERVER_ERROR, ModelProviderError),
    ],
)
def test_embedded_gateway_error_becomes_typed_exception(payload, expected_exc):
    """业务层不该再自己去读 raw['error']['code']。"""
    normalizer = resolve_normalizer(payload, protocol="chat")
    with pytest.raises(expected_exc) as exc_info:
        normalizer.normalize(payload, context={"model": "m", "provider": "openai"})

    exc = exc_info.value
    assert exc.metadata["raw_error"] == payload["error"]


def test_rate_limit_error_carries_status_code():
    normalizer = resolve_normalizer(fx.GATEWAY_RATE_LIMIT, protocol="chat")
    with pytest.raises(ModelRateLimitError) as exc_info:
        normalizer.normalize(fx.GATEWAY_RATE_LIMIT)
    assert exc_info.value.status_code == 429
