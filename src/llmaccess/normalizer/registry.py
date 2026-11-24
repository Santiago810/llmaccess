"""Normalizer 注册表与响应结构探测。

选择 normalizer 时以**响应实际结构**为准，protocol 只作为提示。原因是
litellm 会把部分 provider 的响应先转成 OpenAI chat 结构再返回（例如用
``litellm.completion`` 调 Anthropic，拿到的是 ``choices[0].message``
而不是 Anthropic 原生的 ``content[]``）。只按 protocol 硬选会解析错。

这样 ``AnthropicNormalizer`` / ``GeminiNormalizer`` 依然会在拿到 provider
原生结构时被用上（自定义 provider、或直连 SDK 的场景）。
"""

from typing import Any, Dict, Optional

from ..config import (
    PROTOCOL_CHAT,
    PROTOCOL_GEMINI_NATIVE,
    PROTOCOL_MESSAGES,
    PROTOCOL_RESPONSES,
)
from .anthropic import AnthropicNormalizer
from .base import ResponseNormalizer, as_dict
from .chat import ChatNormalizer
from .gemini import GeminiNormalizer
from .responses import ResponsesNormalizer

_CHAT = ChatNormalizer()
_RESPONSES = ResponsesNormalizer()
_GEMINI = GeminiNormalizer()
_ANTHROPIC = AnthropicNormalizer()

#: protocol -> 默认 normalizer。litellm 统一过的协议都落到 chat。
_BY_PROTOCOL: Dict[str, ResponseNormalizer] = {
    PROTOCOL_CHAT: _CHAT,
    PROTOCOL_RESPONSES: _RESPONSES,
    PROTOCOL_GEMINI_NATIVE: _GEMINI,
    # 经 litellm.completion 调用时 Anthropic 会被转成 chat 结构；
    # 拿到原生结构时下面的 detect 会纠正回 AnthropicNormalizer。
    PROTOCOL_MESSAGES: _CHAT,
}

#: provider -> normalizer 覆盖项
_BY_PROVIDER: Dict[str, ResponseNormalizer] = {}


def register_normalizer(
    normalizer: ResponseNormalizer,
    *,
    provider: Optional[str] = None,
    protocol: Optional[str] = None,
) -> None:
    """注册自定义 normalizer。provider 优先级高于 protocol。"""
    if provider:
        _BY_PROVIDER[provider] = normalizer
    if protocol:
        _BY_PROTOCOL[protocol] = normalizer
    if not provider and not protocol:
        raise ValueError("register_normalizer requires provider or protocol")


def detect_normalizer(data: Any) -> Optional[ResponseNormalizer]:
    """按响应结构判断该用哪个 normalizer；判断不出来返回 None。"""
    try:
        payload = as_dict(data)
    except Exception:
        return None

    if "choices" in payload:
        return _CHAT
    if "candidates" in payload or "usageMetadata" in payload:
        return _GEMINI
    if "output" in payload and isinstance(payload.get("output"), list):
        return _RESPONSES
    # Anthropic: content 是 block 列表，且带 stop_reason
    if isinstance(payload.get("content"), list) and (
        "stop_reason" in payload or payload.get("type") == "message"
    ):
        return _ANTHROPIC
    return None


def get_normalizer(
    *, protocol: str = PROTOCOL_CHAT, provider: Optional[str] = None
) -> ResponseNormalizer:
    """按 provider / protocol 取默认 normalizer。"""
    if provider and provider in _BY_PROVIDER:
        return _BY_PROVIDER[provider]
    return _BY_PROTOCOL.get(protocol, _CHAT)


def resolve_normalizer(
    response: Any, *, protocol: str = PROTOCOL_CHAT, provider: Optional[str] = None
) -> ResponseNormalizer:
    """结合响应结构和配置选出 normalizer。

    provider 显式注册过就直接用；否则以探测到的结构为准，探测失败再回退到
    protocol 的默认值。
    """
    if provider and provider in _BY_PROVIDER:
        return _BY_PROVIDER[provider]
    detected = detect_normalizer(response)
    if detected is not None:
        return detected
    return get_normalizer(protocol=protocol, provider=provider)


__all__ = [
    "get_normalizer",
    "resolve_normalizer",
    "detect_normalizer",
    "register_normalizer",
    "ChatNormalizer",
    "ResponsesNormalizer",
    "GeminiNormalizer",
    "AnthropicNormalizer",
]
