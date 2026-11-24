"""统一 Response 语义。

不同 provider 的返回结构差异很大（OpenAI chat 的 ``choices[0].message.content``、
OpenAI Responses 的 ``output[].content[].text``、Gemini 的
``candidates[].content.parts[].text``），这里把它们统一成 ``ModelResponse``：

- common 字段做统一（text / reasoning / usage / finish_reason）
- provider-specific 信息保留在 ``metadata`` 和 ``raw_response``，不强行抽象
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# OutputItem.type 的取值
ITEM_TEXT = "text"
ITEM_REASONING = "reasoning"
ITEM_TOOL_CALL = "tool_call"


@dataclass
class OutputItem:
    """模型输出的一个片段。

    一次回复可能包含多个片段：思考过程、正文、工具调用等。
    """

    type: str
    text: Optional[str] = None
    reasoning: Optional[str] = None
    tool_call: Optional[dict] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Usage:
    """统一的 token 用量。

    某个 provider 不提供的字段保持 ``None``，不伪造数据。
    """

    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    cached_input_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """转成 dict，便于落日志。省略值为 None 的字段。"""
        out = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "reasoning_tokens": self.reasoning_tokens,
        }
        return {k: v for k, v in out.items() if v is not None}


@dataclass
class ModelResponse:
    """所有模型统一返回的响应对象。"""

    id: Optional[str] = None
    model: Optional[str] = None
    output: List[OutputItem] = field(default_factory=list)
    usage: Optional[Usage] = None
    finish_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    raw_response: Any = None

    @property
    def text(self) -> str:
        """所有 text 片段拼接后的正文，不含思考内容。"""
        return "".join(
            item.text for item in self.output if item.type == ITEM_TEXT and item.text
        )

    #: ``text`` 的别名，与 OpenAI Responses API 的命名保持一致。
    @property
    def output_text(self) -> str:
        return self.text

    @property
    def reasoning(self) -> Optional[str]:
        """所有思考片段拼接后的内容；没有则返回 None。"""
        parts = [
            item.reasoning
            for item in self.output
            if item.type == ITEM_REASONING and item.reasoning
        ]
        if not parts:
            return None
        return "".join(parts)

    @property
    def tool_calls(self) -> List[dict]:
        """所有工具调用。"""
        return [
            item.tool_call
            for item in self.output
            if item.type == ITEM_TOOL_CALL and item.tool_call
        ]


__all__ = [
    "ModelResponse",
    "OutputItem",
    "Usage",
    "ITEM_TEXT",
    "ITEM_REASONING",
    "ITEM_TOOL_CALL",
]
