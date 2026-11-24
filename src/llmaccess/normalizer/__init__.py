"""Response Normalizer：把各 provider 的响应统一成 ``ModelResponse``。"""

from .anthropic import AnthropicNormalizer
from .base import (
    DEFAULT_THINK_TOKEN,
    ResponseNormalizer,
    as_dict,
    extract_think,
    raise_for_embedded_error,
)
from .chat import ChatNormalizer
from .gemini import GeminiNormalizer
from .registry import (
    detect_normalizer,
    get_normalizer,
    register_normalizer,
    resolve_normalizer,
)
from .responses import ResponsesNormalizer

__all__ = [
    "ResponseNormalizer",
    "ChatNormalizer",
    "ResponsesNormalizer",
    "GeminiNormalizer",
    "AnthropicNormalizer",
    "get_normalizer",
    "resolve_normalizer",
    "detect_normalizer",
    "register_normalizer",
    "extract_think",
    "as_dict",
    "raise_for_embedded_error",
    "DEFAULT_THINK_TOKEN",
]
