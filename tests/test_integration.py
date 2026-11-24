"""集成测试：打真实模型。

默认跳过；设置 ``LLMACCESS_RUN_INTEGRATION=1`` 且配置好实际模型才会跑::

    LLMACCESS_RUN_INTEGRATION=1 pytest tests/test_integration.py -v
"""

import os

import pytest

from llmaccess import (
    EVENT_TEXT_DELTA,
    ModelError,
    ModelFactory,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv('LLMACCESS_RUN_INTEGRATION', os.getenv('MT_RUN_INTEGRATION')) != '1',
        reason='set LLMACCESS_RUN_INTEGRATION=1 to run tests against real models',
    ),
]

MSGS = [
    {"role": "system", "content": "Be terse."},
    {"role": "user", "content": "What is 2+2? Answer with just the number."},
]


# 每个 alias 走的协议不同：chat / responses / 自定义 gemini provider
@pytest.mark.parametrize("alias", ["qwen3.5", "gpt5", "gemini3", "glm5.2"])
def test_generate_returns_text_and_usage(alias):
    model = ModelFactory.create(alias)
    response = model.generate(MSGS, max_tokens=2000)

    assert "4" in response.text
    assert response.usage is not None
    assert response.usage.input_tokens > 0
    assert response.finish_reason
    assert response.raw_response is not None


@pytest.mark.parametrize("alias", ["qwen3.5", "gpt5"])
def test_stream(alias):
    model = ModelFactory.create(alias)
    chunks = [
        e.text
        for e in model.stream(MSGS, max_tokens=2000)
        if e.type == EVENT_TEXT_DELTA
    ]
    assert "4" in "".join(chunks)


@pytest.mark.parametrize("alias", ["qwen3.5", "gemini3"])
def test_agenerate(alias):
    import asyncio

    model = ModelFactory.create(alias)
    response = asyncio.run(
        model.agenerate(MSGS, max_tokens=2000)
    )
    assert "4" in response.text


def test_gemini_thinking_visibility_toggle():
    """gemini3 的 includeThoughts 控制思考内容是否返回。

    参数按 provider 原样下发（配置或单次调用的 generation_config），不由本库翻译。
    注意该模型无法关闭思考本身——includeThoughts=false 时 thoughtsTokenCount
    依然大于 0。
    """
    model = ModelFactory.create("gemini3")

    def thinking(include):
        return {"generation_config": {"thinkingConfig": {"includeThoughts": include}}}

    visible = model.generate(MSGS, **thinking(True))
    assert visible.reasoning

    hidden = model.generate(MSGS, **thinking(False))
    assert not hidden.reasoning
    # 思考 token 仍然产生，只是内容不返回
    assert hidden.usage.reasoning_tokens > 0


def test_bad_request_raises_typed_exception():
    from llmaccess import ModelBadRequestError

    model = ModelFactory.create("gpt5")
    with pytest.raises(ModelBadRequestError):
        # gpt-5.5 已不支持 reasoning_effort=minimal
        model.generate(MSGS, reasoning={"effort": "minimal"})


def test_unknown_model_raises():
    from llmaccess import ModelConfig

    model = ModelFactory.from_config(
        ModelConfig(
            alias="bogus",
            model="no-such-model-xyz",
            provider="openai",
            api_base=os.getenv("API_BASE"),
            api_key=os.getenv("API_KEY"),
        )
    )
    with pytest.raises(ModelError):
        model.generate(MSGS)
