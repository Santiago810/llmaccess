"""异常统一化测试（需求 24.7）。

验证 timeout / rate limit / authentication / bad request / provider error /
invalid response 都被转成统一异常，且保留 ``original_exception``。
"""

import asyncio

import litellm
import pytest

from llmaccess import (
    ModelAuthenticationError,
    ModelBadRequestError,
    ModelConfig,
    ModelError,
    ModelFactory,
    ModelProviderError,
    ModelRateLimitError,
    ModelResponseError,
    ModelTimeoutError,
    is_retryable,
)

from . import fixtures as fx

MSGS = [{"role": "user", "content": "hi"}]


@pytest.fixture
def model():
    return ModelFactory.from_config(
        ModelConfig(
            alias="test",
            model="test-model",
            provider="openai",
            api_base="http://localhost/v1",
            api_key="sk-test",
        )
    )


#: 这几个异常类的 __init__ 还要求一个 httpx.Response
_NEEDS_RESPONSE = {
    litellm.exceptions.PermissionDeniedError,
    litellm.exceptions.NotFoundError,
    litellm.exceptions.UnprocessableEntityError,
}


def _litellm_error(cls, **kwargs):
    """构造 litellm 异常实例。各异常类必填参数不同，这里按需补齐。"""
    if cls in _NEEDS_RESPONSE:
        import httpx

        kwargs["response"] = httpx.Response(
            status_code=403, request=httpx.Request("POST", "http://localhost/v1")
        )
    return cls(
        message="boom",
        model="test-model",
        llm_provider="openai",
        **kwargs,
    )


@pytest.mark.parametrize(
    "litellm_exc,expected",
    [
        (litellm.exceptions.Timeout, ModelTimeoutError),
        (litellm.exceptions.AuthenticationError, ModelAuthenticationError),
        (litellm.exceptions.PermissionDeniedError, ModelAuthenticationError),
        (litellm.exceptions.RateLimitError, ModelRateLimitError),
        (litellm.exceptions.BadRequestError, ModelBadRequestError),
        (litellm.exceptions.ContextWindowExceededError, ModelBadRequestError),
        (litellm.exceptions.ContentPolicyViolationError, ModelBadRequestError),
        (litellm.exceptions.NotFoundError, ModelBadRequestError),
        (litellm.exceptions.ServiceUnavailableError, ModelProviderError),
        (litellm.exceptions.InternalServerError, ModelProviderError),
        (litellm.exceptions.APIConnectionError, ModelProviderError),
    ],
)
def test_provider_exception_mapped(monkeypatch, model, litellm_exc, expected):
    def boom(**kwargs):
        raise _litellm_error(litellm_exc)

    monkeypatch.setattr(litellm, "completion", boom)

    with pytest.raises(expected) as exc_info:
        model.generate(MSGS)

    exc = exc_info.value
    # 底层异常必须保留，方便排查
    assert isinstance(exc.original_exception, litellm_exc)
    assert exc.model == "test-model"
    assert exc.provider == "openai"
    assert exc.protocol == "chat"


def test_timeout_from_builtin_timeout_error(monkeypatch, model):
    """非 litellm 的 TimeoutError 也要映射成 ModelTimeoutError。"""

    def boom(**kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr(litellm, "completion", boom)
    with pytest.raises(ModelTimeoutError):
        model.generate(MSGS)


def test_invalid_response_becomes_response_error(monkeypatch, model):
    """结构不合法的响应要抛 ModelResponseError，而不是静默返回空。"""
    monkeypatch.setattr(litellm, "completion", lambda **kw: {"id": "x", "choices": []})
    with pytest.raises(ModelResponseError):
        model.generate(MSGS)


def test_embedded_rate_limit_error_in_200_body(monkeypatch, model):
    """网关把 429 包在 HTTP 200 里，也要抛 ModelRateLimitError。"""
    monkeypatch.setattr(litellm, "completion", lambda **kw: fx.GATEWAY_RATE_LIMIT)
    with pytest.raises(ModelRateLimitError) as exc_info:
        model.generate(MSGS)
    assert exc_info.value.status_code == 429


def test_async_path_maps_exceptions(monkeypatch, model):
    async def boom(**kwargs):
        raise _litellm_error(litellm.exceptions.RateLimitError)

    monkeypatch.setattr(litellm, "acompletion", boom)

    with pytest.raises(ModelRateLimitError):
        asyncio.run(model.agenerate(MSGS))


def test_stream_maps_exceptions(monkeypatch, model):
    def boom(**kwargs):
        raise _litellm_error(litellm.exceptions.ServiceUnavailableError)

    monkeypatch.setattr(litellm, "completion", boom)

    with pytest.raises(ModelProviderError):
        list(model.stream(MSGS))


def test_request_id_recorded_in_error_metadata(monkeypatch, model):
    def boom(**kwargs):
        raise _litellm_error(litellm.exceptions.BadRequestError)

    monkeypatch.setattr(litellm, "completion", boom)

    with pytest.raises(ModelBadRequestError) as exc_info:
        model.generate(MSGS)
    assert "request_id" in exc_info.value.metadata


# --- 可重试性分类 -----------------------------------------------------------


@pytest.mark.parametrize(
    "exc,retryable",
    [
        (ModelTimeoutError("t"), True),
        (ModelRateLimitError("r"), True),
        (ModelProviderError("p"), True),
        (ModelBadRequestError("b"), False),
        (ModelAuthenticationError("a"), False),
        (ModelResponseError("v"), False),
        (ModelError("generic"), False),
    ],
)
def test_is_retryable_classification(exc, retryable):
    assert is_retryable(exc) is retryable


def test_exception_str_includes_context():
    exc = ModelRateLimitError(
        "slow down", model="m", provider="openai", protocol="chat", status_code=429
    )
    text = str(exc)
    assert "slow down" in text
    assert "model=m" in text
    assert "status_code=429" in text


def test_rate_limit_retry_after_preserved():
    exc = ModelRateLimitError("slow", retry_after=12.5)
    assert exc.retry_after == 12.5
