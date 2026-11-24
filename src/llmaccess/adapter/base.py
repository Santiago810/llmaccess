"""ModelAdapter 抽象。

业务层只依赖这个接口，不感知 provider 与 protocol：

    model = ModelFactory.create("gpt5")
    response = model.generate(messages)
    print(response.text)
"""

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Iterator, List, Optional

from ..config import ModelConfig
from ..response import ModelResponse
from ..stream import StreamEvent


class ModelAdapter(ABC):
    """统一的模型调用接口。"""

    def __init__(self, config: ModelConfig):
        self.config = config

    @property
    def model(self) -> str:
        """真实模型名。"""
        return self.config.model

    @property
    def alias(self) -> str:
        return self.config.alias

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(alias={self.config.alias!r}, "
            f"model={self.config.model!r}, provider={self.config.provider!r}, "
            f"protocol={self.config.protocol!r})"
        )

    @abstractmethod
    def generate(self, messages: List[dict], **kwargs: Any) -> ModelResponse:
        """同步生成。"""

    @abstractmethod
    async def agenerate(self, messages: List[dict], **kwargs: Any) -> ModelResponse:
        """异步生成。"""

    def generate_n(
        self, messages: List[dict], *, n: int = 1, **kwargs: Any
    ) -> List[ModelResponse]:
        """一次请求返回多个候选结果。默认不支持。"""
        raise NotImplementedError(f"{type(self).__name__} does not support generate_n")

    async def agenerate_n(
        self, messages: List[dict], *, n: int = 1, **kwargs: Any
    ) -> List[ModelResponse]:
        """``generate_n`` 的异步版本。默认不支持。"""
        raise NotImplementedError(f"{type(self).__name__} does not support agenerate_n")

    @abstractmethod
    def stream(self, messages: List[dict], **kwargs: Any) -> Iterator[StreamEvent]:
        """同步流式生成。"""

    @abstractmethod
    def astream(self, messages: List[dict], **kwargs: Any) -> AsyncIterator[StreamEvent]:
        """异步流式生成。"""

    def embed(self, texts, **kwargs: Any) -> Optional[List[List[float]]]:
        """文本向量化。默认不支持。"""
        raise NotImplementedError(f"{type(self).__name__} does not support embeddings")

    def compute_ppl(self, conversations: List[dict], tokenizer, **kwargs: Any):
        """计算对话中 assistant 部分的 PPL。默认不支持。"""
        raise NotImplementedError(f"{type(self).__name__} does not support compute_ppl")


__all__ = ["ModelAdapter"]
