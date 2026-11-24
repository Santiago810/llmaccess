"""OpenAI Chat Completions 协议的 normalizer。

覆盖所有 OpenAI-compatible 端点：官方 OpenAI、vLLM、以及网关上的
qwen / glm / deepseek 等。响应结构为 ``choices[0].message.content``。
"""

from typing import Any, Dict, List, Optional

from ..response import (
    ITEM_REASONING,
    ITEM_TEXT,
    ITEM_TOOL_CALL,
    ModelResponse,
    OutputItem,
    Usage,
)
from ..stream import (
    EVENT_FINISH,
    EVENT_REASONING_DELTA,
    EVENT_TEXT_DELTA,
    EVENT_TOOL_CALL_DELTA,
    EVENT_USAGE,
    StreamEvent,
)
from .base import (
    DEFAULT_THINK_TOKEN,
    ResponseNormalizer,
    as_dict,
    extract_think,
    raise_for_embedded_error,
)


def normalize_usage(raw: Optional[Dict[str, Any]]) -> Optional[Usage]:
    """OpenAI 风格 usage -> 统一 Usage。

    ``prompt_tokens`` -> ``input_tokens``、``completion_tokens`` -> ``output_tokens``。
    provider 没给的字段保持 None。
    """
    if not raw:
        return None

    completion_details = raw.get("completion_tokens_details") or {}
    prompt_details = raw.get("prompt_tokens_details") or {}

    known = {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "completion_tokens_details",
        "prompt_tokens_details",
    }
    metadata = {
        k: v for k, v in raw.items() if k not in known and v is not None
    }

    return Usage(
        input_tokens=raw.get("prompt_tokens"),
        output_tokens=raw.get("completion_tokens"),
        total_tokens=raw.get("total_tokens"),
        cached_input_tokens=prompt_details.get("cached_tokens"),
        reasoning_tokens=completion_details.get("reasoning_tokens"),
        metadata=metadata,
    )


def _extract_reasoning(message: Dict[str, Any]) -> Optional[str]:
    """取出模型单独返回的思考字段（字段名各家不同）。"""
    for key in ("reasoning_content", "reasoning", "thinking"):
        value = message.get(key)
        if value:
            return value if isinstance(value, str) else str(value)

    # Anthropic 风格的 thinking_blocks 也可能出现在 litellm 的 chat 响应里
    blocks = message.get("thinking_blocks")
    if blocks:
        parts = [b.get("thinking", "") for b in blocks if isinstance(b, dict)]
        joined = "".join(p for p in parts if p)
        if joined:
            return joined
    return None


class ChatNormalizer(ResponseNormalizer):
    protocol = "chat"

    def normalize(
        self,
        response: Any,
        *,
        context: Optional[Dict[str, Any]] = None,
        think_token: str = DEFAULT_THINK_TOKEN,
    ) -> ModelResponse:
        context = context or {}
        data = as_dict(response)
        raise_for_embedded_error(data, context)

        choices = data.get("choices") or []
        if not choices:
            from ..exceptions import ModelResponseError

            raise ModelResponseError(
                "chat response contains no choices",
                metadata={"raw": data},
                **context,
            )

        choice = choices[0]
        message = choice.get("message") or {}
        # 老式 completions 端点把内容放在 choice.text
        text = message.get("content") or choice.get("text") or ""
        reasoning = _extract_reasoning(message)

        # 没有独立思考字段时，尝试从正文里剥 <think> 标签
        if not reasoning:
            reasoning, text = extract_think(text, think_token)
        elif text:
            text = text.strip()

        output: List[OutputItem] = []
        if reasoning:
            output.append(OutputItem(type=ITEM_REASONING, reasoning=reasoning.strip()))
        if text:
            output.append(OutputItem(type=ITEM_TEXT, text=text))

        for call in message.get("tool_calls") or []:
            output.append(OutputItem(type=ITEM_TOOL_CALL, tool_call=call))

        metadata = {**context, "protocol": self.protocol}
        if data.get("system_fingerprint"):
            metadata["system_fingerprint"] = data["system_fingerprint"]
        provider_fields = message.get("provider_specific_fields")
        if provider_fields:
            metadata["provider_specific_fields"] = provider_fields

        return ModelResponse(
            id=data.get("id"),
            model=data.get("model"),
            output=output,
            usage=normalize_usage(data.get("usage")),
            finish_reason=choice.get("finish_reason"),
            metadata=metadata,
            raw_response=data,
        )

    def normalize_chunk(
        self, chunk: Any, *, context: Optional[Dict[str, Any]] = None
    ) -> List[StreamEvent]:
        context = context or {}
        data = as_dict(chunk)
        events: List[StreamEvent] = []

        choices = data.get("choices") or []
        if choices:
            choice = choices[0]
            delta = choice.get("delta") or {}

            reasoning = _extract_reasoning(delta)
            if reasoning:
                events.append(
                    StreamEvent(
                        type=EVENT_REASONING_DELTA,
                        reasoning=reasoning,
                        raw_chunk=data,
                    )
                )

            content = delta.get("content")
            if content:
                events.append(
                    StreamEvent(type=EVENT_TEXT_DELTA, text=content, raw_chunk=data)
                )

            for call in delta.get("tool_calls") or []:
                events.append(
                    StreamEvent(
                        type=EVENT_TOOL_CALL_DELTA, tool_call=call, raw_chunk=data
                    )
                )

            if choice.get("finish_reason"):
                events.append(
                    StreamEvent(
                        type=EVENT_FINISH,
                        finish_reason=choice["finish_reason"],
                        raw_chunk=data,
                    )
                )

        usage = normalize_usage(data.get("usage"))
        if usage:
            events.append(StreamEvent(type=EVENT_USAGE, usage=usage, raw_chunk=data))

        return events


__all__ = ["ChatNormalizer", "normalize_usage"]
