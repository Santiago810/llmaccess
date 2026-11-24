"""Adapter / Factory 层测试。

全程 mock 在 LiteLLM 边界，不发真实请求。
"""

import asyncio

import litellm
import pytest

from llmaccess import (
    ModelConfig,
    ModelFactory,
    ModelResponse,
)
from llmaccess.config import load_model_config
from llmaccess.params import build_payload
from llmaccess.request import ModelRequest

from . import fixtures as fx

MSGS = [{"role": "system", "content": "be terse"}, {"role": "user", "content": "hi"}]


def make_model(**overrides):
    kwargs = dict(
        alias="test",
        model="test-model",
        provider="openai",
        api_base="http://localhost/v1",
        api_key="sk-test",
    )
    kwargs.update(overrides)
    return ModelFactory.from_config(ModelConfig(**kwargs))


class Recorder:
    """记录传给 litellm 的参数，并返回预置响应。"""

    def __init__(self, response):
        self.response = response
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.response

    @property
    def last(self):
        return self.calls[-1]


# --- 基本调用 ---------------------------------------------------------------


def test_generate_returns_model_response(monkeypatch):
    recorder = Recorder(fx.CHAT_RESPONSE)
    monkeypatch.setattr(litellm, "completion", recorder)

    result = make_model().generate(MSGS)

    assert isinstance(result, ModelResponse)
    assert result.text == "4"
    assert recorder.last["messages"] == MSGS
    assert recorder.last["model"] == "openai/test-model"


def test_agenerate(monkeypatch):
    async def fake(**kwargs):
        return fx.CHAT_RESPONSE

    monkeypatch.setattr(litellm, "acompletion", fake)
    result = asyncio.run(make_model().agenerate(MSGS))
    assert result.text == "4"


@pytest.mark.parametrize('protocol', ['chat', 'responses'])
@pytest.mark.parametrize('method', ['generate', 'agenerate', 'generate_n', 'agenerate_n', 'stream', 'astream'])
def test_call_model_override_keeps_config_and_provider(monkeypatch, protocol, method):
    response = fx.CHAT_RESPONSE if protocol == 'chat' else fx.RESPONSES_RESPONSE
    chunks = fx.CHAT_STREAM_CHUNKS if protocol == 'chat' else fx.RESPONSES_STREAM_CHUNKS
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        return iter(chunks) if kwargs.get('stream') else response

    async def afake(**kwargs):
        calls.append(kwargs)
        if kwargs.get('stream'):
            async def events():
                for chunk in chunks:
                    yield chunk
            return events()
        return response

    monkeypatch.setattr(litellm, 'completion' if protocol == 'chat' else 'responses', fake)
    monkeypatch.setattr(litellm, 'acompletion' if protocol == 'chat' else 'aresponses', afake)
    model = make_model(protocol=protocol)

    def invoke(**kwargs):
        result = getattr(model, method)(MSGS, **kwargs)
        if method == 'astream':
            async def collect():
                return [event async for event in result]
            return asyncio.run(collect())
        if method.startswith('a'):
            return asyncio.run(result)
        return list(result) if method == 'stream' else result

    invoke(model='override-model')
    invoke()
    assert [call['model'] for call in calls] == ['openai/override-model', 'openai/test-model']
    assert all(call['api_base'] == model.config.api_base for call in calls)
    assert model.config.model == 'test-model'


@pytest.mark.parametrize('model_name', ['', '   ', 123])
def test_invalid_call_model_is_rejected_before_provider(monkeypatch, model_name):
    from llmaccess import ModelConfigError

    recorder = Recorder(fx.CHAT_RESPONSE)
    monkeypatch.setattr(litellm, 'completion', recorder)
    with pytest.raises(ModelConfigError, match='model'):
        make_model().generate(MSGS, model=model_name)
    assert recorder.calls == []


def test_generate_n_returns_one_response_per_choice(monkeypatch):
    recorder = Recorder(fx.CHAT_RESPONSE_MULTI)
    monkeypatch.setattr(litellm, "completion", recorder)

    results = make_model().generate_n(MSGS, n=3)

    assert [r.text for r in results] == ["4", "four", "4"]
    assert [r.metadata["choice_index"] for r in results] == [0, 1, 2]
    assert recorder.last["n"] == 3


def test_agenerate_n_returns_one_response_per_choice(monkeypatch):
    async def fake(**kwargs):
        return fx.CHAT_RESPONSE_MULTI

    monkeypatch.setattr(litellm, "acompletion", fake)
    results = asyncio.run(make_model().agenerate_n(MSGS, n=3))
    assert [r.text for r in results] == ["4", "four", "4"]


def test_generate_n_falls_back_to_single_choice(monkeypatch):
    monkeypatch.setattr(litellm, "completion", Recorder(fx.CHAT_RESPONSE))

    results = make_model().generate_n(MSGS, n=1)

    assert len(results) == 1
    assert results[0].text == "4"


def test_responses_protocol_uses_input_and_responses_api(monkeypatch):
    recorder = Recorder(fx.RESPONSES_RESPONSE)
    monkeypatch.setattr(litellm, "responses", recorder)

    result = make_model(protocol="responses").generate(MSGS)

    assert result.text == "pong"
    # Responses 协议用 input 而不是 messages
    assert recorder.last["input"] == MSGS
    assert "messages" not in recorder.last


def test_metadata_records_observability_fields(monkeypatch):
    monkeypatch.setattr(litellm, "completion", Recorder(fx.CHAT_RESPONSE))
    result = make_model().generate(MSGS)

    assert result.metadata["alias"] == "test"
    assert result.metadata["provider"] == "openai"
    assert result.metadata["protocol"] == "chat"
    assert result.metadata["request_id"]
    assert result.metadata["latency_ms"] >= 0


def test_trace_id_header_sent(monkeypatch):
    recorder = Recorder(fx.CHAT_RESPONSE)
    monkeypatch.setattr(litellm, "completion", recorder)
    make_model().generate(MSGS)
    assert "Trace-Id" in recorder.last["extra_headers"]


# --- 参数构造 ---------------------------------------------------------------


def test_no_unrequested_params_sent(monkeypatch):
    """不显式给的参数不能塞默认值。

    历史实现总是发 temperature，导致 GPT 系列必须再手动 del。
    """
    recorder = Recorder(fx.CHAT_RESPONSE)
    monkeypatch.setattr(litellm, "completion", recorder)

    make_model().generate(MSGS)

    assert "temperature" not in recorder.last
    assert "top_p" not in recorder.last
    assert "max_tokens" not in recorder.last


def test_explicit_params_forwarded(monkeypatch):
    recorder = Recorder(fx.CHAT_RESPONSE)
    monkeypatch.setattr(litellm, "completion", recorder)

    make_model().generate(MSGS, temperature=0.7, top_p=0.9, max_tokens=100)

    assert recorder.last["temperature"] == 0.7
    assert recorder.last["top_p"] == 0.9
    assert recorder.last["max_tokens"] == 100


def test_config_defaults_applied_and_overridable(monkeypatch):
    recorder = Recorder(fx.CHAT_RESPONSE)
    monkeypatch.setattr(litellm, "completion", recorder)

    model = make_model(temperature=0.1)
    model.generate(MSGS)
    assert recorder.last["temperature"] == 0.1

    model.generate(MSGS, temperature=0.9)
    assert recorder.last["temperature"] == 0.9


@pytest.mark.parametrize(
    "overrides,expected",
    [({}, 0.05), ({"temperature": 0.9}, 0.9), ({"temperature": 0.0}, 0.0)],
)
def test_config_temperature_reaches_provider(monkeypatch, overrides, expected):
    recorder = Recorder(fx.CHAT_RESPONSE)
    monkeypatch.setattr(litellm, "completion", recorder)
    model = ModelFactory.create(
        "local_vllm",
        env={"LLMACCESS_MODEL_local_vllm":
             "model=m,provider=vllm,temperature=0.05,api_base=127.0.0.1"},
    )

    model.generate(MSGS, **overrides)

    assert recorder.last["temperature"] == expected
    # api_base 只写 IP 也能用：归一化补全协议、端口和路径
    assert recorder.last["api_base"] == "http://127.0.0.1:8000/v1"


def test_responses_protocol_maps_max_tokens(monkeypatch):
    recorder = Recorder(fx.RESPONSES_RESPONSE)
    monkeypatch.setattr(litellm, "responses", recorder)

    make_model(protocol="responses").generate(MSGS, max_tokens=50)

    assert recorder.last["max_output_tokens"] == 50
    assert "max_tokens" not in recorder.last


def test_unknown_kwargs_passed_through(monkeypatch):
    recorder = Recorder(fx.CHAT_RESPONSE)
    monkeypatch.setattr(litellm, "completion", recorder)

    make_model().generate(MSGS, response_format={"type": "json_object"}, seed=42)

    assert recorder.last["response_format"] == {"type": "json_object"}
    assert recorder.last["seed"] == 42


# --- provider 专有参数（思考等）全部走 extra_params ---------------------------


def test_extra_params_forwards_arbitrary_provider_params():
    """任意 provider 参数通过 extra_params 透传，不需要在 ModelConfig 上加字段。"""
    config = ModelConfig(
        alias="g", model="GLM-5.3", provider="openai",
        extra_params={"reasoning_effort": "low", "frequency_penalty": 0.3},
    )
    payload = build_payload(ModelRequest(messages=MSGS), config)
    assert payload["reasoning_effort"] == "low"
    assert payload["frequency_penalty"] == 0.3


def test_extra_params_forwards_nested_params():
    """嵌套结构（含 extra_body 深层路径）原样透传。"""
    config = ModelConfig(
        alias="gpt", model="GPT-5.5", provider="openai", protocol="responses",
        extra_params={
            "reasoning": {"effort": "high"},
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
    )
    payload = build_payload(ModelRequest(messages=MSGS), config)
    assert payload["reasoning"] == {"effort": "high"}
    assert payload["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


def test_gemini_thinking_config_comes_from_extra_params():
    """Gemini 的 thinkingConfig 由配置给出，不按模型名推断。

    gemini-3.1-pro-preview 会拒绝任何 thinkingLevel 取值，而且不传
    thinkingConfig 时思考也关不掉——这类模型差异只有配置能表达。
    """
    config = ModelConfig(
        alias="gem", model="Gemini-3.1", provider="gemini_gateway",
        protocol="gemini_native",
        extra_params={"generation_config": {"thinkingConfig": {"includeThoughts": True}}},
    )
    payload = build_payload(ModelRequest(messages=MSGS), config)
    assert payload["generation_config"]["thinkingConfig"] == {"includeThoughts": True}


def test_per_call_extra_params_overrides_config():
    """generate(msgs, reasoning_effort=...) 这类未知 kwargs 也能覆盖 config。"""
    config = ModelConfig(
        alias="g", model="GLM-5.3", provider="openai",
        extra_params={"reasoning_effort": "low"},
    )
    payload = build_payload(
        ModelRequest.from_kwargs(MSGS, reasoning_effort="high"), config
    )
    assert payload["reasoning_effort"] == "high"

    # 未显式要求时，config 里的 extra_params 生效
    payload = build_payload(ModelRequest(messages=MSGS), config)
    assert payload["reasoning_effort"] == "low"


def test_unknown_yaml_fields_collected_into_extra_params():
    """YAML / 环境变量里未知的字段自动进 extra_params，无需改代码。"""
    config = load_model_config("glm", env={
        "LLMACCESS_MODEL_glm":
            "model=GLM-5.3,api_base=http://x/v1,api_key=sk-x,reasoning_effort=low",
    })
    assert config.extra_params == {"reasoning_effort": "low"}
    payload = build_payload(ModelRequest(messages=MSGS), config)
    assert payload["reasoning_effort"] == "low"


def test_no_thinking_params_invented_for_model_families():
    """不再按模型名猜 chat_template_kwargs / reasoning_effort。"""
    for model in ("Qwen3.5-397B-A17B", "GLM-5.3", "DeepSeek-V4-Pro"):
        payload = build_payload(
            ModelRequest(messages=MSGS), ModelConfig(alias="m", model=model)
        )
        assert "reasoning_effort" not in payload
        assert "extra_body" not in payload


# --- 流式 -------------------------------------------------------------------


def test_stream_yields_unified_events(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **kw: iter(fx.CHAT_STREAM_CHUNKS))

    events = list(make_model().stream(MSGS))
    text = "".join(e.text for e in events if e.text)
    assert text == "1, 2, 3"


def test_stream_requests_usage(monkeypatch):
    recorder = Recorder(iter(fx.CHAT_STREAM_CHUNKS))
    monkeypatch.setattr(litellm, "completion", recorder)

    list(make_model().stream(MSGS))

    assert recorder.last["stream"] is True
    assert recorder.last["stream_options"] == {"include_usage": True}


def test_collect_stream_aggregates(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **kw: iter(fx.CHAT_STREAM_CHUNKS))

    result = make_model().collect_stream(MSGS)
    assert result.text == "1, 2, 3"
    assert result.reasoning == "counting..."
    assert result.finish_reason == "stop"
    assert result.usage.total_tokens == 39


def test_astream(monkeypatch):
    async def fake(**kwargs):
        async def gen():
            for chunk in fx.CHAT_STREAM_CHUNKS:
                yield chunk

        return gen()

    monkeypatch.setattr(litellm, "acompletion", fake)

    async def run():
        return [e async for e in make_model().astream(MSGS)]

    events = asyncio.run(run())
    assert "".join(e.text for e in events if e.text) == "1, 2, 3"


# --- Embedding --------------------------------------------------------------


class FakeEmbeddingResponse:
    def __init__(self, vectors):
        self.data = [
            {"index": i, "embedding": v} for i, v in enumerate(vectors)
        ]


def test_embed_returns_vectors_in_order(monkeypatch):
    monkeypatch.setattr(
        litellm,
        "embedding",
        lambda **kw: FakeEmbeddingResponse([[0.1234567, 0.2], [0.3, 0.4]]),
    )
    result = make_model().embed(["a", "b"])
    assert len(result) == 2
    # 默认保留 5 位有效数字
    assert result[0][0] == 0.12346


def test_embed_batches(monkeypatch):
    calls = []

    def fake(**kwargs):
        calls.append(kwargs["input"])
        return FakeEmbeddingResponse([[0.1]] * len(kwargs["input"]))

    monkeypatch.setattr(litellm, "embedding", fake)

    result = make_model().embed(["a", "b", "c"], batch_size=2)
    assert [len(c) for c in calls] == [2, 1]
    assert len(result) == 3


def test_embed_accepts_single_string(monkeypatch):
    monkeypatch.setattr(litellm, "embedding", lambda **kw: FakeEmbeddingResponse([[0.5]]))
    assert make_model().embed("hello") == [[0.5]]


def test_embed_empty_input_short_circuits(monkeypatch):
    def should_not_call(**kwargs):
        raise AssertionError("should not call the API for empty input")

    monkeypatch.setattr(litellm, "embedding", should_not_call)
    assert make_model().embed([]) == []


# --- compute_ppl ------------------------------------------------------------


class FakeTokenizer:
    """按空格切词的最小 tokenizer，够用来验证偏移计算。"""

    def apply_chat_template(self, conversations, tokenize=False, add_generation_prompt=False):
        parts = [f"<{m['role']}>{m['content']}" for m in conversations]
        if add_generation_prompt:
            parts.append("<assistant>")
        return " ".join(parts)

    def encode(self, text, add_special_tokens=False):
        return text.split()


def test_compute_ppl(monkeypatch):
    # 3 个 assistant token，logprob 均为 -1 -> ppl = e^1
    monkeypatch.setattr(
        litellm,
        "text_completion",
        lambda **kw: {
            "choices": [{"logprobs": {"token_logprobs": [None, -1.0, -1.0, -1.0]}}]
        },
    )
    conversations = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "a b"},
    ]
    ppl = make_model().compute_ppl(conversations, FakeTokenizer())
    assert ppl == pytest.approx(2.71828, rel=1e-4)


def test_compute_ppl_requires_assistant_turn(monkeypatch):
    monkeypatch.setattr(litellm, "text_completion", lambda **kw: {})
    result = make_model().compute_ppl(
        [{"role": "user", "content": "hi"}], FakeTokenizer()
    )
    assert result is None


def test_compute_ppl_missing_logprobs_raises(monkeypatch):
    from llmaccess import ModelResponseError

    monkeypatch.setattr(litellm, "text_completion", lambda **kw: {"choices": [{}]})
    conversations = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "a b"},
    ]
    with pytest.raises(ModelResponseError):
        make_model().compute_ppl(conversations, FakeTokenizer())


# --- Factory ----------------------------------------------------------------


def test_factory_creates_from_env(monkeypatch):
    ModelFactory.clear_cache()
    env = {
        "LLMACCESS_MODEL_qwen3.5": "model=Qwen3.5-397B,api_base=http://gw/v1,api_key=sk-x",
    }
    model = ModelFactory.create("qwen3.5", env=env, cache=False)
    assert model.model == "Qwen3.5-397B"
    assert model.config.api_base == "http://gw/v1"
    assert model.config.protocol == "chat"


def test_factory_caches_instances(monkeypatch):
    ModelFactory.clear_cache()
    env = {"LLMACCESS_MODEL_qwen3.5": "model=Q,api_base=http://gw/v1,api_key=sk-x"}
    a = ModelFactory.create("qwen3.5", env=env)
    b = ModelFactory.create("qwen3.5", env=env)
    assert a is b
    ModelFactory.clear_cache()


def test_factory_overrides_bypass_cache():
    ModelFactory.clear_cache()
    env = {"LLMACCESS_MODEL_qwen3.5": "model=Q,api_base=http://gw/v1,api_key=sk-x"}
    a = ModelFactory.create("qwen3.5", env=env)
    b = ModelFactory.create("qwen3.5", env=env, temperature=0.5)
    assert a is not b
    assert b.config.temperature == 0.5
    ModelFactory.clear_cache()


def test_factory_unknown_alias_raises():
    from llmaccess import ModelConfigError

    with pytest.raises(ModelConfigError):
        ModelFactory.create("does-not-exist", env={}, cache=False)


def test_adapter_repr_has_no_secrets():
    model = make_model()
    assert "sk-test" not in repr(model)
    assert "test-model" in repr(model)
