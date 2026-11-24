# 异步与流式

[返回 README](../README.md) · [English](streaming.en.md)

## 统一返回与调用参数

无论底层协议如何，一律传入 OpenAI 风格的 messages，统一返回 `ModelResponse`。
正文、思考、工具调用分别通过 `text`、`reasoning`、`tool_calls` 读取；原始返回在
`raw_response` 中，provider 特有信息在 `metadata` 中。未提供的用量字段保持 `None`。

函数式入口也可用：`create_model("chat")`。例如
`ModelFactory.create("chat", temperature=0.7, timeout=30)` 可覆盖默认参数。
单次调用可用 `model.generate(messages, model="another-chat-model")` 覆盖真实模型名，
沿用当前别名的 provider、协议和连接设置，不修改缓存中的配置。

## 同步流式

```python
from llmaccess import ModelFactory

model = ModelFactory.create("chat")
messages = [{"role": "user", "content": "用一句话介绍你自己。"}]
for event in model.stream(messages):
    if event.type == "text_delta":
        print(event.text, end="", flush=True)
```

## 异步请求与流式

```python
import asyncio
from llmaccess import ModelFactory

async def main():
    model = ModelFactory.create("chat")
    messages = [{"role": "user", "content": "用一句话介绍你自己。"}]
    response = await model.agenerate(messages)
    print(response.text)
    async for event in model.astream(messages):
        if event.type == "text_delta":
            print(event.text, end="", flush=True)

asyncio.run(main())
```

同步流式使用 `model.stream(messages)`，异步流式使用 `model.astream(messages)`。
事件包括 `text_delta`、`reasoning_delta`、`tool_call_delta`、`usage`、`finish`，
实际返回取决于 provider 的流式能力。
