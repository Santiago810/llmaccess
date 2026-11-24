"""OpenAI Responses 协议的 normalizer。

响应结构为 ``output[].content[].text``，思考内容单独作为 ``type="reasoning"``
的 output item（其 ``summary`` 才是可读文本）。usage 字段名与 chat 不同：
``input_tokens`` / ``output_tokens``。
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

#: 表示"正文"的 content part 类型
_TEXT_PART_TYPES = {"output_text", "text", "summary_text"}

#: 工具调用类 output item
_TOOL_ITEM_TYPES = {
    "function_call",
    "custom_tool_call",
    "file_search_call",
    "web_search_call",
    "computer_call",
    "mcp_call",
}


def normalize_usage(raw: Optional[Dict[str, Any]]) -> Optional[Usage]:
    """Responses 风格 usage -> 统一 Usage。"""
    if not raw:
        return None

    input_details = raw.get("input_tokens_details") or {}
    output_details = raw.get("output_tokens_details") or {}

    known = {
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "input_tokens_details",
        "output_tokens_details",
    }
    metadata = {k: v for k, v in raw.items() if k not in known and v is not None}

    return Usage(
        input_tokens=raw.get("input_tokens"),
        output_tokens=raw.get("output_tokens"),
        total_tokens=raw.get("total_tokens"),
        cached_input_tokens=input_details.get("cached_tokens"),
        reasoning_tokens=output_details.get("reasoning_tokens"),
        metadata=metadata,
    )


def _reasoning_text(item: Dict[str, Any]) -> Optional[str]:
    """从 reasoning item 里取可读文本。

    正文可能在 ``summary``（list 或 str）或 ``content`` 里。
    """
    summary = item.get("summary")
    if isinstance(summary, str) and summary.strip():
        return summary
    if isinstance(summary, list):
        parts = []
        for part in summary:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("text"):
                parts.append(part["text"])
        if parts:
            return "".join(parts)

    for part in item.get("content") or []:
        if isinstance(part, dict) and part.get("text"):
            return part["text"]
    return None


class ResponsesNormalizer(ResponseNormalizer):
    protocol = "responses"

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

        output: List[OutputItem] = []
        text_chunks: List[str] = []

        for item in data.get("output") or []:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")

            if item_type == "reasoning":
                reasoning = _reasoning_text(item)
                if reasoning:
                    output.append(
                        OutputItem(
                            type=ITEM_REASONING,
                            reasoning=reasoning.strip(),
                            metadata={"id": item.get("id")},
                        )
                    )
                continue

            if item_type in _TOOL_ITEM_TYPES:
                output.append(
                    OutputItem(
                        type=ITEM_TOOL_CALL,
                        tool_call=item,
                        metadata={"id": item.get("id")},
                    )
                )
                continue

            # message / 其它带 content 的 item
            for part in item.get("content") or []:
                if not isinstance(part, dict):
                    continue
                if part.get("type") in _TEXT_PART_TYPES and part.get("text"):
                    text_chunks.append(part["text"])

        text = "".join(text_chunks)
        # 少数模型仍会把 <think> 写在正文里
        inline_reasoning, text = extract_think(text, think_token)
        if inline_reasoning:
            output.append(OutputItem(type=ITEM_REASONING, reasoning=inline_reasoning))
        if text:
            output.append(OutputItem(type=ITEM_TEXT, text=text))

        metadata = {**context, "protocol": self.protocol}
        if data.get("status"):
            metadata["status"] = data["status"]
        if data.get("incomplete_details"):
            metadata["incomplete_details"] = data["incomplete_details"]

        # Responses 没有 finish_reason，用 status 表达终止原因
        finish_reason = data.get("status")
        incomplete = data.get("incomplete_details") or {}
        if isinstance(incomplete, dict) and incomplete.get("reason"):
            finish_reason = incomplete["reason"]

        return ModelResponse(
            id=data.get("id"),
            model=data.get("model"),
            output=output,
            usage=normalize_usage(data.get("usage")),
            finish_reason=finish_reason,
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

        if event_type == "response.output_text.delta":
            delta = data.get("delta")
            if delta:
                events.append(
                    StreamEvent(type=EVENT_TEXT_DELTA, text=delta, raw_chunk=data)
                )

        elif event_type == "response.reasoning_summary_text.delta":
            delta = data.get("delta")
            if delta:
                events.append(
                    StreamEvent(
                        type=EVENT_REASONING_DELTA, reasoning=delta, raw_chunk=data
                    )
                )

        elif event_type in ("response.completed", "response.incomplete", "response.failed"):
            payload = as_dict(data.get("response")) if data.get("response") else {}
            status = payload.get("status") or event_type.split(".")[-1]
            events.append(
                StreamEvent(type=EVENT_FINISH, finish_reason=status, raw_chunk=data)
            )
            usage = normalize_usage(payload.get("usage"))
            if usage:
                events.append(
                    StreamEvent(type=EVENT_USAGE, usage=usage, raw_chunk=data)
                )

        return events


__all__ = ["ResponsesNormalizer", "normalize_usage"]
