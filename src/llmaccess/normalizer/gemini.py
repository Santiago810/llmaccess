"""Gemini GenerateContent 协议的 normalizer。

响应结构为 ``candidates[].content.parts[].text``，思考片段靠 part 上的
``thought: true`` 标记区分，usage 在 ``usageMetadata`` 里且字段名是驼峰。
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
    """``usageMetadata`` -> 统一 Usage。

    Gemini 的 ``totalTokenCount`` 已经含思考 token，而
    ``candidatesTokenCount`` 不含，两者不能直接相减当作输出，原样映射即可。
    """
    if not raw:
        return None

    known = {
        "promptTokenCount",
        "candidatesTokenCount",
        "totalTokenCount",
        "cachedContentTokenCount",
        "thoughtsTokenCount",
    }
    metadata = {k: v for k, v in raw.items() if k not in known and v is not None}

    return Usage(
        input_tokens=raw.get("promptTokenCount"),
        output_tokens=raw.get("candidatesTokenCount"),
        total_tokens=raw.get("totalTokenCount"),
        cached_input_tokens=raw.get("cachedContentTokenCount"),
        reasoning_tokens=raw.get("thoughtsTokenCount"),
        metadata=metadata,
    )


def _split_parts(parts: List[Any]) -> Dict[str, Any]:
    """把 parts 拆成正文 / 思考 / 工具调用三类。"""
    text_chunks: List[str] = []
    reasoning_chunks: List[str] = []
    tool_calls: List[dict] = []
    signatures: List[str] = []

    for part in parts or []:
        if not isinstance(part, dict):
            continue

        if part.get("functionCall"):
            tool_calls.append(part["functionCall"])
            continue

        # thoughtSignature 是 provider-specific 的元信息，不是可读文本
        if part.get("thoughtSignature"):
            signatures.append(part["thoughtSignature"])

        text = part.get("text")
        if not text:
            continue
        if part.get("thought"):
            reasoning_chunks.append(text)
        else:
            text_chunks.append(text)

    return {
        "text": "".join(text_chunks),
        "reasoning": "".join(reasoning_chunks),
        "tool_calls": tool_calls,
        "signatures": signatures,
    }


class GeminiNormalizer(ResponseNormalizer):
    protocol = "gemini_native"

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

        candidates = data.get("candidates") or []
        if not candidates:
            from ..exceptions import ModelBadRequestError, ModelResponseError

            # 内容被安全策略拦掉时没有 candidates，只有 promptFeedback
            feedback = data.get("promptFeedback") or {}
            if feedback.get("blockReason"):
                raise ModelBadRequestError(
                    f"prompt blocked by provider: {feedback['blockReason']}",
                    metadata={"prompt_feedback": feedback},
                    **context,
                )
            raise ModelResponseError(
                "gemini response contains no candidates",
                metadata={"raw": data},
                **context,
            )

        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        split = _split_parts(parts)

        text = split["text"]
        reasoning = split["reasoning"]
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
        for call in split["tool_calls"]:
            output.append(OutputItem(type=ITEM_TOOL_CALL, tool_call=call))

        metadata = {**context, "protocol": self.protocol}
        if data.get("responseId"):
            metadata["response_id"] = data["responseId"]
        if data.get("modelVersion"):
            metadata["model_version"] = data["modelVersion"]
        if split["signatures"]:
            metadata["thought_signatures"] = split["signatures"]
        if candidate.get("safetyRatings"):
            metadata["safety_ratings"] = candidate["safetyRatings"]

        return ModelResponse(
            id=data.get("responseId"),
            model=data.get("modelVersion"),
            output=output,
            usage=normalize_usage(data.get("usageMetadata")),
            finish_reason=candidate.get("finishReason"),
            metadata=metadata,
            raw_response=data,
        )

    def normalize_chunk(
        self, chunk: Any, *, context: Optional[Dict[str, Any]] = None
    ) -> List[StreamEvent]:
        context = context or {}
        data = as_dict(chunk)
        events: List[StreamEvent] = []

        for candidate in data.get("candidates") or []:
            parts = (candidate.get("content") or {}).get("parts") or []
            split = _split_parts(parts)
            if split["reasoning"]:
                events.append(
                    StreamEvent(
                        type=EVENT_REASONING_DELTA,
                        reasoning=split["reasoning"],
                        raw_chunk=data,
                    )
                )
            if split["text"]:
                events.append(
                    StreamEvent(type=EVENT_TEXT_DELTA, text=split["text"], raw_chunk=data)
                )
            if candidate.get("finishReason"):
                events.append(
                    StreamEvent(
                        type=EVENT_FINISH,
                        finish_reason=candidate["finishReason"],
                        raw_chunk=data,
                    )
                )

        usage = normalize_usage(data.get("usageMetadata"))
        if usage:
            events.append(StreamEvent(type=EVENT_USAGE, usage=usage, raw_chunk=data))

        return events


__all__ = ["GeminiNormalizer", "normalize_usage"]
