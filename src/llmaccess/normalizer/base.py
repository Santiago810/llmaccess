"""ResponseNormalizer 基类与公共工具。

职责：把 provider 的原始/litellm 响应转换成项目自己的 ``ModelResponse``。
litellm 虽然已经做了一层统一，但它的结构不等于本项目的 ``ModelResponse``，
所以仍然显式做一次项目级 normalization。
"""

import re
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

from ..exceptions import (
    ModelBadRequestError,
    ModelError,
    ModelProviderError,
    ModelRateLimitError,
    ModelResponseError,
)
from ..response import ModelResponse

#: 思考内容的默认标签，历史实现用的是 ``<think>``。
DEFAULT_THINK_TOKEN = "think"


def extract_think(
    text: Optional[str], think_token: str = DEFAULT_THINK_TOKEN
) -> Tuple[Optional[str], str]:
    """从正文里剥出 ``<think>...</think>`` 包裹的思考内容。

    返回 ``(reasoning, text)``。没有思考内容时 reasoning 为 None。
    只有结束标签没有开始标签的情况也能处理（部分模型会截断开头）。
    """
    if not text:
        return None, ""

    start_tag = f"<{think_token}>"
    end_tag = f"</{think_token}>"
    pattern = rf"{re.escape(start_tag)}(.*?){re.escape(end_tag)}"

    m = re.search(pattern, text, re.S)
    if m:
        reasoning = m.group(1).strip()
        final_text = re.sub(pattern, "", text, flags=re.S).strip()
        return reasoning or None, final_text

    if end_tag in text:
        reasoning, _, final_text = text.partition(end_tag)
        return reasoning.strip() or None, final_text.strip()

    return None, text.strip()


def as_dict(response: Any) -> Dict[str, Any]:
    """把 litellm 的 pydantic 对象或 SDK 对象转成 dict。"""
    if isinstance(response, dict):
        return response
    for attr in ("model_dump", "dict"):
        fn = getattr(response, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:  # pragma: no cover - 极少数对象 dump 会失败
                continue
    raise ModelResponseError(
        f"cannot convert response of type {type(response).__name__} to dict",
        metadata={"response_type": type(response).__name__},
    )


def _coerce_code(value: Any) -> Optional[int]:
    """错误 code 可能是 int 也可能是 '429' 这种字符串。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        m = re.search(r"\d{3}", value)
        if m:
            return int(m.group(0))
    return None


def raise_for_embedded_error(data: Dict[str, Any], context: Dict[str, Any]) -> None:
    """网关会把错误包在 HTTP 200 的 body 里，这里识别并抛成统一异常。

    形如 ``{"error": {"code": 429, "message": "...", "status": "..."}}``。
    历史实现是让业务层自己去读 ``response['raw']['error']['code']``，
    provider 结构一变业务就要改。
    """
    error = data.get("error")
    if not error:
        return

    if isinstance(error, str):
        message, code = error, None
    elif isinstance(error, dict):
        message = error.get("message") or error.get("cause") or str(error)
        code = _coerce_code(error.get("code")) or _coerce_code(error.get("status"))
    else:
        message, code = str(error), None

    kwargs = dict(context)
    kwargs["status_code"] = code
    kwargs["metadata"] = {"raw_error": error}

    if code == 429:
        raise ModelRateLimitError(message, **kwargs)
    if code in (400, 422):
        raise ModelBadRequestError(message, **kwargs)
    if code in (401, 403):
        from ..exceptions import ModelAuthenticationError

        raise ModelAuthenticationError(message, **kwargs)
    if code and code >= 500:
        raise ModelProviderError(message, **kwargs)
    raise ModelError(message, **kwargs)


class ResponseNormalizer(ABC):
    """把某种协议的响应转成 ``ModelResponse``。"""

    #: 用于填充 ``ModelResponse.metadata['protocol']``
    protocol: str = "unknown"

    @abstractmethod
    def normalize(
        self,
        response: Any,
        *,
        context: Optional[Dict[str, Any]] = None,
        think_token: str = DEFAULT_THINK_TOKEN,
    ) -> ModelResponse:
        """转换一个非流式响应。"""

    def normalize_chunk(self, chunk: Any, *, context: Optional[Dict[str, Any]] = None):
        """转换一个流式 chunk，返回 ``list[StreamEvent]``。

        默认不支持流式，需要的子类自行覆盖。
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support streaming"
        )


__all__ = [
    "ResponseNormalizer",
    "extract_think",
    "as_dict",
    "raise_for_embedded_error",
    "DEFAULT_THINK_TOKEN",
]
