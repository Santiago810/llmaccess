# Async and streaming

[Back to README](../README.en.md) · [中文](streaming.md)

## Unified responses and call parameters

Always pass OpenAI-style messages. Generation returns `ModelResponse`: read
`text`, `reasoning` and `tool_calls`. Provider-specific data remains in `metadata`
and `raw_response`; usage fields not supplied by the provider remain `None`.

The function-style entry point `create_model("chat")` is also available.
`ModelFactory.create("chat", temperature=0.7, timeout=30)` overrides defaults.
Use `model.generate(messages, model="another-chat-model")` to override the actual
model for one call, keeping the alias's provider, protocol and connection settings
without modifying its cached configuration.

## Synchronous streaming

```python
from llmaccess import ModelFactory

model = ModelFactory.create("chat")
messages = [{"role": "user", "content": "Introduce yourself in one sentence."}]
for event in model.stream(messages):
    if event.type == "text_delta":
        print(event.text, end="", flush=True)
```

## Async requests and streaming

```python
import asyncio
from llmaccess import ModelFactory

async def main():
    model = ModelFactory.create("chat")
    messages = [{"role": "user", "content": "Introduce yourself in one sentence."}]
    response = await model.agenerate(messages)
    print(response.text)
    async for event in model.astream(messages):
        if event.type == "text_delta":
            print(event.text, end="", flush=True)

asyncio.run(main())
```

Use `model.stream(messages)` for synchronous streaming and `model.astream(messages)`
for asynchronous streaming. Event types are `text_delta`, `reasoning_delta`,
`tool_call_delta`, `usage` and `finish`, subject to provider capabilities.
