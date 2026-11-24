"""统一 Request 语义。

业务层构造 ``ModelRequest`` 时始终使用 OpenAI 风格的 messages
（``[{"role": "user", "content": "..."}]``）；各 provider 需要的其它格式
（比如 Gemini 的 ``contents`` / ``systemInstruction``）由底层 provider 负责转换。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ModelRequest:
    """一次模型调用的请求参数。"""

    messages: List[dict]

    #: 单次调用的真实模型名，沿用 ModelConfig 的 provider 路由。
    model: Optional[str] = None

    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None

    tools: Optional[list] = None
    tool_choice: Optional[Any] = None

    stream: bool = False
    timeout: Optional[float] = None

    #: 直接透传给 provider 的额外 body 字段。
    extra_body: Optional[dict] = None
    #: 直接透传给 provider 的额外 header。
    extra_headers: Optional[dict] = None

    #: 其它需要透传给 litellm 的参数（response_format、seed、reasoning_effort、
    #: thinking 等 provider 专有字段）。
    extra_params: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_kwargs(cls, messages: List[dict], **kwargs: Any) -> "ModelRequest":
        """从松散的 kwargs 构造请求。

        已知字段落到对应属性上，其余的收进 ``extra_params`` 透传，
        这样调用方可以直接传 provider 支持的任意参数而不用改这个类。
        """
        known = {f for f in cls.__dataclass_fields__ if f not in ("messages", "extra_params")}
        init_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in known}
        return cls(messages=messages, extra_params=kwargs, **init_kwargs)


__all__ = ["ModelRequest"]
