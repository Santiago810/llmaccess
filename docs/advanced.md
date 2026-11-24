# 思考、向量和异常

[返回 README](../README.md) · [English](advanced.en.md)

思考参数不由本库翻译：各家的字段名、取值和语义差别太大，按模型名猜只会猜错，
一律写进别名的 `extra_params`（见[额外 provider 参数](configuration.md#额外-provider-参数)），
调用方只管 `model.generate(messages)`，思考内容从 `response.reasoning` 读。

各协议的写法：

```yaml
models:
  glm:                         # OpenAI-compatible chat：顶层 reasoning_effort
    model: GLM-5.3
    api_base: ${API_BASE}
    api_key: ${API_KEY}
    extra_params:
      reasoning_effort: low
  gpt5:                        # Responses：嵌套 reasoning.effort
    protocol: responses
    model: GPT-5.5
    api_base: ${API_BASE}
    api_key: ${API_KEY}
    extra_params:
      reasoning:
        effort: low
  qwen:                        # vLLM 上的 qwen / deepseek：chat_template_kwargs
    provider: vllm
    model: Qwen3.5-397B-A17B
    api_base: 127.0.0.1:8000
    extra_params:
      extra_body:
        chat_template_kwargs:
          enable_thinking: false
  gemini3:                     # Gemini 原生 thinkingConfig
    provider: gemini_gateway
    protocol: gemini_native
    model: Gemini-3.1-Pro-Preview-Third
    api_base: ${API_BASE}
    api_key: ${API_KEY}
    extra_params:
      generation_config:
        thinkingConfig:
          includeThoughts: true
  claude:                      # Anthropic 扩展思考：thinking.budget_tokens
    provider: anthropic
    protocol: messages
    model: ${CLAUDE_MODEL}
    api_base: ${API_BASE}
    api_key: ${API_KEY}
    extra_params:
      thinking:
        type: enabled
        budget_tokens: 4096
```

要临时改一次，用同名 kwargs 覆盖配置即可，例如
`model.generate(messages, reasoning_effort="high")`。

是否支持思考、支持哪些级别，取决于具体模型，配错了由 provider 报错——
比如 Gemini-3.1-Pro-Preview 拒绝任何 `thinkingLevel` 取值，所以上面只写
`includeThoughts`。另外 `includeThoughts: false` 只是不返回思考内容，
该模型的思考关不掉，思考 token 照样产生。

在共用 YAML 中添加向量模型别名，密钥继续从项目 `.env` 读取：

```yaml
models:
  embedding:
    model: your-embedding-model
    api_base: https://gateway.example/v1
    api_key: ${LLM_API_KEY}
```

```python
from llmaccess import ModelFactory

model = ModelFactory.create("embedding")
vectors = model.embed(["hello", "world"], round_digits=None)
print(len(vectors))
```

`embed` 默认做有效数字舍入，需要原精度时传入 `round_digits=None`。
`compute_ppl(conversations, tokenizer)` 保留，但需支持相关 logprobs 的接口和匹配的 tokenizer。

```python
from llmaccess import ModelError, ModelFactory, is_retryable

try:
    model = ModelFactory.create("chat")
    response = model.generate([{"role": "user", "content": "你好"}])
except ModelError as error:
    print(type(error).__name__, is_retryable(error))
```

超时、限流、provider 错误可重试；鉴权、参数、配置错误不应盲目重试。
限流错误的 `retry_after` 可用于退避，底层异常在 `original_exception` 中。
HTTP 200 body 内的错误也会转换为统一异常。传输层重试交给 LiteLLM，避免多层无限重试。
原始返回、底层异常及 provider 日志可能包含敏感信息，不应直接公开。
