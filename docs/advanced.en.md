# Reasoning, embeddings and errors

[Back to README](../README.en.md) · [中文](advanced.md)

Reasoning parameters are not translated by this library: field names, values and
semantics differ too much between providers for model-name guessing to be
correct. Put them in the alias's `extra_params` (see
[Extra provider parameters](configuration.en.md#extra-provider-parameters)); callers just invoke
`model.generate(messages)` and read `response.reasoning`.

One form per protocol:

```yaml
models:
  glm:                         # OpenAI-compatible chat: top-level reasoning_effort
    model: GLM-5.3
    api_base: ${API_BASE}
    api_key: ${API_KEY}
    extra_params:
      reasoning_effort: low
  gpt5:                        # Responses: nested reasoning.effort
    protocol: responses
    model: GPT-5.5
    api_base: ${API_BASE}
    api_key: ${API_KEY}
    extra_params:
      reasoning:
        effort: low
  qwen:                        # qwen / deepseek on vLLM: chat_template_kwargs
    provider: vllm
    model: Qwen3.5-397B-A17B
    api_base: 127.0.0.1:8000
    extra_params:
      extra_body:
        chat_template_kwargs:
          enable_thinking: false
  gemini3:                     # Gemini native thinkingConfig
    provider: gemini_gateway
    protocol: gemini_native
    model: Gemini-3.1-Pro-Preview-Third
    api_base: ${API_BASE}
    api_key: ${API_KEY}
    extra_params:
      generation_config:
        thinkingConfig:
          includeThoughts: true
  claude:                      # Anthropic extended thinking: thinking.budget_tokens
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

To change one call, pass the same key as a keyword argument, for example
`model.generate(messages, reasoning_effort="high")`.

Whether reasoning is supported, and at which levels, depends on the model; the
provider reports invalid combinations. Gemini-3.1-Pro-Preview, for instance,
rejects every `thinkingLevel` value, which is why only `includeThoughts` appears
above. Note that `includeThoughts: false` only hides the reasoning content — that
model cannot disable reasoning, so reasoning tokens are still produced.

Add an embedding alias to shared YAML and reuse the key from the project `.env`:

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

`embed` rounds to significant digits by default; use `round_digits=None` to preserve
precision. `compute_ppl(conversations, tokenizer)` is retained but requires a
compatible tokenizer and endpoint supporting the necessary logprobs.

```python
from llmaccess import ModelError, ModelFactory, is_retryable

try:
    model = ModelFactory.create("chat")
    response = model.generate([{"role": "user", "content": "Hello"}])
except ModelError as error:
    print(type(error).__name__, is_retryable(error))
```

Timeout, rate-limit and provider errors are retryable; authentication, request
and configuration errors should not be blindly retried. Rate-limit errors retain
`retry_after`; underlying exceptions are in `original_exception`. Error bodies
inside HTTP 200 responses are also normalized. LiteLLM handles transport retries;
avoid stacking unbounded retry loops. Raw responses, underlying exceptions and
provider logs may contain sensitive data.
