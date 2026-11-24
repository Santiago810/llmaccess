"""流式输出统一化测试（需求 24.6）。

验证不同 provider 的 chunk 都能转成统一的 ``text_delta`` / ``finish`` / ``usage``。
"""

import pytest

from llmaccess import (
    EVENT_FINISH,
    EVENT_REASONING_DELTA,
    EVENT_TEXT_DELTA,
    EVENT_USAGE,
)
from llmaccess.normalizer import (
    AnthropicNormalizer,
    ChatNormalizer,
    GeminiNormalizer,
    ResponsesNormalizer,
)

from . import fixtures as fx


def collect(normalizer, chunks):
    events = []
    for chunk in chunks:
        events.extend(normalizer.normalize_chunk(chunk))
    return events


def summarize(events):
    """返回 (拼接的正文, 拼接的思考, finish_reason, usage)。"""
    text = "".join(e.text for e in events if e.type == EVENT_TEXT_DELTA and e.text)
    reasoning = "".join(
        e.reasoning for e in events if e.type == EVENT_REASONING_DELTA and e.reasoning
    )
    finish = next((e.finish_reason for e in events if e.type == EVENT_FINISH), None)
    usage = next((e.usage for e in events if e.type == EVENT_USAGE), None)
    return text, reasoning, finish, usage


@pytest.mark.parametrize(
    "normalizer,chunks,expected_finish",
    [
        (ChatNormalizer(), fx.CHAT_STREAM_CHUNKS, "stop"),
        (ResponsesNormalizer(), fx.RESPONSES_STREAM_CHUNKS, "completed"),
        (GeminiNormalizer(), fx.GEMINI_STREAM_CHUNKS, "STOP"),
        (AnthropicNormalizer(), fx.ANTHROPIC_STREAM_CHUNKS, "end_turn"),
    ],
)
def test_all_protocols_emit_text_finish_usage(normalizer, chunks, expected_finish):
    """四种协议都要能产出 text_delta / finish / usage 三类事件。"""
    events = collect(normalizer, chunks)
    text, reasoning, finish, usage = summarize(events)

    assert text == "1, 2, 3"
    assert reasoning == "thinking" or reasoning == "counting..."
    assert finish == expected_finish
    assert usage is not None
    assert usage.input_tokens is not None
    assert usage.output_tokens is not None


def test_chat_stream_usage_values():
    events = collect(ChatNormalizer(), fx.CHAT_STREAM_CHUNKS)
    _, _, _, usage = summarize(events)
    assert usage.input_tokens == 25
    assert usage.output_tokens == 14
    assert usage.total_tokens == 39


def test_gemini_stream_separates_thought_from_text():
    events = collect(GeminiNormalizer(), fx.GEMINI_STREAM_CHUNKS)
    text, reasoning, _, _ = summarize(events)
    assert text == "1, 2, 3"
    assert reasoning == "thinking"


def test_stream_event_types_are_known():
    known = {EVENT_TEXT_DELTA, EVENT_REASONING_DELTA, EVENT_FINISH, EVENT_USAGE}
    for normalizer, chunks in [
        (ChatNormalizer(), fx.CHAT_STREAM_CHUNKS),
        (ResponsesNormalizer(), fx.RESPONSES_STREAM_CHUNKS),
        (GeminiNormalizer(), fx.GEMINI_STREAM_CHUNKS),
        (AnthropicNormalizer(), fx.ANTHROPIC_STREAM_CHUNKS),
    ]:
        for event in collect(normalizer, chunks):
            assert event.type in known, f"unexpected event type {event.type}"


def test_empty_chunks_produce_no_events():
    """没有内容的 chunk（比如只带 role 的首包）不应产生事件。"""
    events = ChatNormalizer().normalize_chunk(
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}
    )
    assert events == []
