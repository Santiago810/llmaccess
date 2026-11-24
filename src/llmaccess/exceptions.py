"""统一模型异常体系。

业务层只需要 catch 这里的异常，不应该 catch openai / anthropic / httpx /
litellm.exceptions 里的任何东西。底层 provider 异常统一转换后，原始异常保留在
``original_exception`` 里方便排查。
"""

from typing import Any, Dict, Optional


class ModelError(Exception):
    """所有模型异常的基类。"""

    def __init__(
        self,
        message: str,
        *,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        protocol: Optional[str] = None,
        status_code: Optional[int] = None,
        original_exception: Optional[BaseException] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.message = message
        self.model = model
        self.provider = provider
        self.protocol = protocol
        self.status_code = status_code
        self.original_exception = original_exception
        self.metadata = metadata or {}

    def __str__(self) -> str:
        parts = [self.message]
        ctx = []
        if self.model:
            ctx.append(f"model={self.model}")
        if self.provider:
            ctx.append(f"provider={self.provider}")
        if self.protocol:
            ctx.append(f"protocol={self.protocol}")
        if self.status_code is not None:
            ctx.append(f"status_code={self.status_code}")
        if ctx:
            parts.append("(" + ", ".join(ctx) + ")")
        return " ".join(parts)


class ModelTimeoutError(ModelError):
    """请求超时。可重试。"""


class ModelAuthenticationError(ModelError):
    """鉴权失败（api_key 无效 / 权限不足）。重试无意义。"""


class ModelRateLimitError(ModelError):
    """被限流（429 / quota 超限）。退避后可重试。"""

    def __init__(self, message: str, *, retry_after: Optional[float] = None, **kwargs):
        super().__init__(message, **kwargs)
        self.retry_after = retry_after


class ModelBadRequestError(ModelError):
    """请求本身不合法（参数错误 / 内容超长 / 被安全策略拒绝）。重试无意义。"""


class ModelProviderError(ModelError):
    """Provider 侧错误（5xx / 连接失败 / 服务不可用）。可重试。"""


class ModelResponseError(ModelError):
    """Provider 返回了无法解析成 ModelResponse 的内容。"""


class ModelConfigError(ModelError):
    """模型配置缺失或非法（alias 未注册 / 环境变量为空）。"""


#: 这些异常属于瞬时错误，退避重试有意义。
RETRYABLE_ERRORS = (ModelTimeoutError, ModelRateLimitError, ModelProviderError)

#: 这些异常重试不会改变结果，应当立即放弃。
FATAL_ERRORS = (ModelAuthenticationError, ModelBadRequestError, ModelConfigError)


def is_retryable(exc: BaseException) -> bool:
    """判断异常是否值得重试。"""
    return isinstance(exc, RETRYABLE_ERRORS)


__all__ = [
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
]
