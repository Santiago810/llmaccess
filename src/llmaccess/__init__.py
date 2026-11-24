"""Unified model access with YAML configuration.

Use ``ModelFactory.create(alias)`` or ``create_model(alias)`` and pass OpenAI-style
messages. Configure aliases in ``~/.llmaccess/config.yaml``.
"""

import logging

from .adapter import LiteLLMAdapter, ModelAdapter, ModelFactory, create_model
from .config import (
    PROTOCOL_CHAT,
    PROTOCOL_GEMINI_NATIVE,
    PROVIDER_GEMINI_GATEWAY,
    PROTOCOL_MESSAGES,
    PROTOCOL_RESPONSES,
    ModelConfig,
    list_aliases,
    load_model_config,
)
from .exceptions import (
    FATAL_ERRORS,
    RETRYABLE_ERRORS,
    ModelAuthenticationError,
    ModelBadRequestError,
    ModelConfigError,
    ModelError,
    ModelProviderError,
    ModelRateLimitError,
    ModelResponseError,
    ModelTimeoutError,
    is_retryable,
)

from .normalizer import (
    AnthropicNormalizer,
    ChatNormalizer,
    GeminiNormalizer,
    ResponseNormalizer,
    ResponsesNormalizer,
    register_normalizer,
)
from .request import ModelRequest
from .response import (
    ITEM_REASONING,
    ITEM_TEXT,
    ITEM_TOOL_CALL,
    ModelResponse,
    OutputItem,
    Usage,
)
from .stream import (
    EVENT_FINISH,
    EVENT_REASONING_DELTA,
    EVENT_TEXT_DELTA,
    EVENT_TOOL_CALL_DELTA,
    EVENT_USAGE,
    StreamEvent,
)

logging.getLogger(__name__).addHandler(logging.NullHandler())

__version__ = "0.1.0"


__all__ = [
    # adapter / factory
    "ModelAdapter",
    "LiteLLMAdapter",
    "ModelFactory",
    "create_model",
    # 数据结构
    "ModelRequest",
    "ModelResponse",
    "OutputItem",
    "Usage",
    "StreamEvent",
    # 输出片段类型
    "ITEM_TEXT",
    "ITEM_REASONING",
    "ITEM_TOOL_CALL",
    # 流式事件类型
    "EVENT_TEXT_DELTA",
    "EVENT_REASONING_DELTA",
    "EVENT_TOOL_CALL_DELTA",
    "EVENT_FINISH",
    "EVENT_USAGE",
    # 配置
    "ModelConfig",
    "load_model_config",
    "list_aliases",
    "PROTOCOL_CHAT",
    "PROTOCOL_RESPONSES",
    "PROTOCOL_MESSAGES",
    "PROTOCOL_GEMINI_NATIVE",
    "PROVIDER_GEMINI_GATEWAY",
    # 异常
    "ModelError",
    "ModelTimeoutError",
    "ModelAuthenticationError",
    "ModelRateLimitError",
    "ModelBadRequestError",
    "ModelProviderError",
    "ModelResponseError",
    "ModelConfigError",
    "RETRYABLE_ERRORS",
    "FATAL_ERRORS",
    "is_retryable",
    # normalizer
    "ResponseNormalizer",
    "ChatNormalizer",
    "ResponsesNormalizer",
    "GeminiNormalizer",
    "AnthropicNormalizer",
    "register_normalizer"
]
