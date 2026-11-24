"""Anthropic Messages 协议的 normalizer。

响应结构为 ``content[].text``，思考片段是 ``type="thinking"`` 的 block，
usage 字段名是 ``input_tokens`` / ``output_tokens`` 且带 cache 相关计数。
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
    """Anthropic usage -> 统一 Usage。"""
    if not raw:
        return None

    input_tokens = raw.get("input_tokens")
    output_tokens = raw.get("output_tokens")
    cache_read = raw.get("cache_read_input_tokens")

    total = None
    if input_tokens is not None and output_tokens is not None:
        total = input_tokens + output_tokens

    known = {"input_tokens", "output_tokens", "cache_read_input_tokens"}
    metadata = {k: v for k, v in raw.items() if k not in known and v is not None}

    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total,
        cached_input_tokens=cache_read,
        # Anthropic 不单独上报 thinking token
        reasoning_tokens=None,
        metadata=metadata,
    )


class AnthropicNormalizer(ResponseNormalizer):
    protocol = "messages"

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

        blocks = data.get("content")
        if blocks is None:
            from ..exceptions import ModelResponseError

            raise ModelResponseError(
                "anthropic response contains no content",
                metadata={"raw": data},
                **context,
            )

        text_chunks: List[str] = []
        reasoning_chunks: List[str] = []
        tool_calls: List[dict] = []

        for block in blocks:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "text" and block.get("text"):
                text_chunks.append(block["text"])
            elif block_type in ("thinking", "redacted_thinking"):
                thinking = block.get("thinking") or block.get("data")
                if thinking:
                    reasoning_chunks.append(thinking)
            elif block_type in ("tool_use", "server_tool_use"):
                tool_calls.append(block)

        text = "".join(text_chunks)
        reasoning = "".join(reasoning_chunks)
        if not reasoning:
            reasoning, text = extract_think(text, think_token)
        else:
            reasoning = reasoning.strip()
            text = text.strip()

        output: List[OutputItem] = []
        if reasoning:
            output.append(OutputItem(type=ITEM_REASONING, reasoning=reasoning))
        if text:
            output.append(OutputItem(type=ITEM_TEXT, text=text))
        for call in tool_calls:
            output.append(OutputItem(type=ITEM_TOOL_CALL, tool_call=call))

        metadata = {**context, "protocol": self.protocol}
        if data.get("stop_sequence"):
            metadata["stop_sequence"] = data["stop_sequence"]
        if data.get("role"):
            metadata["role"] = data["role"]

        return ModelResponse(
            id=data.get("id"),
            model=data.get("model"),
            output=output,
            usage=normalize_usage(data.get("usage")),
            finish_reason=data.get("stop_reason"),
            metadata=metadata,
            raw_response=data,
        )

    def normalize_chunk(
        self, chunk: Any, *, context: Optional[Dict[str, Any]] = None
    ) -> List[StreamEvent]:
        context = context or {}
        data = as_dict(chunk)
        events: List[StreamEvent] = []
        event_type = data.get("type")

        if event_type == "content_block_delta":
            delta = data.get("delta") or {}
            delta_type = delta.get("type")
            if delta_type == "text_delta" and delta.get("text"):
                events.append(
                    StreamEvent(type=EVENT_TEXT_DELTA, text=delta["text"], raw_chunk=data)
                )
            elif delta_type == "thinking_delta" and delta.get("thinking"):
                events.append(
                    StreamEvent(
                        type=EVENT_REASONING_DELTA,
                        reasoning=delta["thinking"],
                        raw_chunk=data,
                    )
                )

        elif event_type == "message_delta":
            delta = data.get("delta") or {}
            if delta.get("stop_reason"):
                events.append(
                    StreamEvent(
                        type=EVENT_FINISH,
                        finish_reason=delta["stop_reason"],
                        raw_chunk=data,
                    )
                )
            usage = normalize_usage(data.get("usage"))
            if usage:
                events.append(StreamEvent(type=EVENT_USAGE, usage=usage, raw_chunk=data))

        return events


__all__ = ["AnthropicNormalizer", "normalize_usage"]
