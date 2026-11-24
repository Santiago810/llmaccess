"""统一 Streaming 事件。

不同 provider 的 streaming chunk 结构不同，统一成 ``StreamEvent`` 后业务层只需要：

    async for event in model.astream(messages):
        if event.type == EVENT_TEXT_DELTA:
            print(event.text, end="")
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from .response import Usage

#: 正文增量
EVENT_TEXT_DELTA = "text_delta"
#: 思考内容增量
EVENT_REASONING_DELTA = "reasoning_delta"
#: 工具调用增量
EVENT_TOOL_CALL_DELTA = "tool_call_delta"
#: 生成结束，携带 finish_reason
EVENT_FINISH = "finish"
#: token 用量（一般在流末尾单独下发）
EVENT_USAGE = "usage"


@dataclass
class StreamEvent:
    """流式输出中的一个事件。"""

    type: str
    text: Optional[str] = None
    reasoning: Optional[str] = None
    tool_call: Optional[dict] = None
    usage: Optional[Usage] = None
    finish_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    raw_chunk: Any = None


__all__ = [
    "StreamEvent",
    "EVENT_TEXT_DELTA",
    "EVENT_REASONING_DELTA",
    "EVENT_TOOL_CALL_DELTA",
    "EVENT_FINISH",
    "EVENT_USAGE",
]
