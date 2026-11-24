"""基于 LiteLLM 的 ModelAdapter 实现。

职责边界：

- **LiteLLM** 负责 provider 选择、协议转换、鉴权、HTTP、传输层重试
- **本类** 负责统一入参、异常映射、日志埋点，并把响应交给 Normalizer
- **Normalizer** 负责把响应语义统一成 ``ModelResponse``

只有这一个实现类。协议差异通过 ``ModelConfig.protocol`` 分发到不同的 litellm
入口（``completion`` / ``responses``），而不是派生出一堆 adapter 子类。
"""

import logging
import math
import os
import time
import uuid
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Optional, TypeVar

from ..config import PROTOCOL_CHAT, PROTOCOL_RESPONSES, ModelConfig
from ..exceptions import (
    ModelAuthenticationError,
    ModelBadRequestError,
    ModelError,
    ModelProviderError,
    ModelRateLimitError,
    ModelResponseError,
    ModelTimeoutError,
)
from ..normalizer import resolve_normalizer
from ..normalizer.base import DEFAULT_THINK_TOKEN, as_dict
from ..params import build_payload
from ..request import ModelRequest
from ..response import ModelResponse
from ..stream import EVENT_FINISH, EVENT_USAGE, StreamEvent
from .base import ModelAdapter

logger = logging.getLogger(__name__)
_Result = TypeVar('_Result')

#: 各协议里承载多候选结果的字段名。目前只有 chat 协议原生支持 ``n`` 采样多个 choice。
_MULTI_CHOICE_FIELD = {
    PROTOCOL_CHAT: "choices",
}

_litellm = None


def _get_litellm():
    """延迟导入 litellm——它比较重，且注册自定义 provider 只需一次。"""
    global _litellm
    if _litellm is None:
        # litellm 在 import 时会去 GitHub 拉 model_prices_and_context_window.json，
        # 内网拉不动（httpx 超时 5s）后回落到包里自带的备份文件——即每次 import 白等
        # 5 秒拿到完全相同的结果。这里直接让它读本地备份。
        # 需要走线上价格表时，显式设成空串即可恢复（litellm 那边是真值判断，
        # 设 "False" 反而仍然会走本地）。
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

        import litellm

        # 网关模型名往往不在 litellm 的模型表里，不要因为参数不认识就报错
        litellm.drop_params = True
        litellm.suppress_debug_info = True

        from ..providers import register_all

        register_all()
        _litellm = litellm
    return _litellm


def _map_exception(exc: BaseException, config: ModelConfig) -> ModelError:
    """把 litellm / provider 异常映射成统一异常。

    已经是 ModelError 的（比如 normalizer 抛的）原样返回。
    """
    if isinstance(exc, ModelError):
        return exc

    litellm = _get_litellm()
    ex = litellm.exceptions

    ctx: Dict[str, Any] = {
        "model": config.model,
        "provider": config.provider,
        "protocol": config.protocol,
        "original_exception": exc,
        "status_code": getattr(exc, "status_code", None),
    }
    message = getattr(exc, "message", None) or str(exc)

    if isinstance(exc, ex.Timeout):
        return ModelTimeoutError(message, **ctx)
    if isinstance(exc, ex.AuthenticationError):
        return ModelAuthenticationError(message, **ctx)
    if isinstance(exc, ex.PermissionDeniedError):
        return ModelAuthenticationError(message, **ctx)
    if isinstance(exc, ex.RateLimitError):
        retry_after = getattr(exc, "retry_after", None)
        return ModelRateLimitError(message, retry_after=retry_after, **ctx)
    if isinstance(exc, ex.ContextWindowExceededError):
        return ModelBadRequestError(message, **ctx)
    if isinstance(exc, ex.ContentPolicyViolationError):
        return ModelBadRequestError(message, **ctx)
    if isinstance(exc, (ex.BadRequestError, ex.UnprocessableEntityError, ex.UnsupportedParamsError)):
        return ModelBadRequestError(message, **ctx)
    if isinstance(exc, ex.NotFoundError):
        return ModelBadRequestError(message, **ctx)
    if isinstance(
        exc,
        (
            ex.ServiceUnavailableError,
            ex.InternalServerError,
            ex.APIConnectionError,
        ),
    ):
        return ModelProviderError(message, **ctx)
    if isinstance(exc, ex.APIResponseValidationError):
        return ModelResponseError(message, **ctx)
    if isinstance(exc, ex.APIError):
        return ModelProviderError(message, **ctx)

    # 非 litellm 异常（比如 asyncio.TimeoutError）
    import asyncio

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return ModelTimeoutError(message, **ctx)

    return ModelError(message, **ctx)


def _extract_raw_payload(response: Any) -> Any:
    """取出自定义 provider 挂在 hidden params 上的原生响应。

    gemini_gateway 必须返回 litellm 的 chat 结构，但那样会丢掉 thought part 和
    usageMetadata，所以原生 body 通过 hidden params 带出来。
    """
    from ..providers.gemini_gateway import RAW_PAYLOAD_KEY

    hidden = getattr(response, "_hidden_params", None)
    if isinstance(hidden, dict) and RAW_PAYLOAD_KEY in hidden:
        return hidden[RAW_PAYLOAD_KEY]
    return None


def _round_sig(x: float, sig: int = 5) -> float:
    """保留 sig 位有效数字。"""
    if x == 0:
        return 0.0
    d = math.ceil(math.log10(abs(x)))
    factor = 10 ** (sig - d)
    return round(x * factor) / factor


class LiteLLMAdapter(ModelAdapter):
    """通过 LiteLLM 访问所有 provider。"""

    def __init__(self, config: ModelConfig, think_token: str = DEFAULT_THINK_TOKEN):
        super().__init__(config)
        config.ensure_connectable()
        self.think_token = think_token

    # -- 内部工具 ---------------------------------------------------------

    def _context(self) -> Dict[str, Any]:
        return {
            "model": self.config.model,
            "provider": self.config.provider,
            "protocol": self.config.protocol,
        }

    def _normalize(
        self, response: Any, request_id: str, latency_ms: float
    ) -> ModelResponse:
        raw = _extract_raw_payload(response)
        target = raw if raw is not None else response

        normalizer = resolve_normalizer(
            target, protocol=self.config.protocol, provider=self.config.provider
        )
        result = normalizer.normalize(
            target,
            context=self._context(),
            think_token=self.think_token,
        )
        result.metadata["alias"] = self.config.alias
        result.metadata["request_id"] = request_id
        result.metadata["latency_ms"] = round(latency_ms, 2)
        self._log_call(result, request_id, latency_ms)
        return result

    def _normalize_all(
        self, response: Any, request_id: str, latency_ms: float
    ) -> List[ModelResponse]:
        """把一次响应里的多个候选结果（比如 ``n`` 采样）分别 normalize。

        chat 协议的响应结构是 ``{..., "choices": [choice0, choice1, ...]}``，现有
        normalizer 只读 ``choices[0]``。这里对每个 choice 构造一份"只含该 choice"的
        浅拷贝，复用单结果的 normalization 和元数据处理。
        """
        raw = _extract_raw_payload(response)
        target = raw if raw is not None else response

        field = _MULTI_CHOICE_FIELD.get(self.config.protocol)
        data = as_dict(target)
        choices = data.get(field) if field else None
        if not choices:
            # 协议不支持多候选，或本次响应只有一个结果，退化为单结果列表
            return [self._normalize(response, request_id, latency_ms)]

        results: List[ModelResponse] = []
        for index, choice in enumerate(choices):
            single = {**data, field: [choice]}
            result = self._normalize(single, request_id, latency_ms)
            result.metadata["choice_index"] = index
            results.append(result)
        return results

    def _log_call(
        self, response: ModelResponse, request_id: str, latency_ms: float
    ) -> None:
        """记录可观测指标。不打印 prompt / 正文，避免敏感数据和日志膨胀。"""
        if not logger.isEnabledFor(logging.INFO):
            return
        usage = response.usage.to_dict() if response.usage else {}
        logger.info(
            "llm call alias=%s model=%s provider=%s protocol=%s request_id=%s "
            "latency_ms=%.1f finish_reason=%s usage=%s",
            self.config.alias,
            self.config.model,
            self.config.provider,
            self.config.protocol,
            request_id,
            latency_ms,
            response.finish_reason,
            usage,
        )

    def _log_error(self, exc: ModelError, request_id: str, latency_ms: float) -> None:
        logger.warning(
            "llm error alias=%s model=%s provider=%s protocol=%s request_id=%s "
            "latency_ms=%.1f error=%s: %s",
            self.config.alias,
            self.config.model,
            self.config.provider,
            self.config.protocol,
            request_id,
            latency_ms,
            type(exc).__name__,
            exc.message,
        )

    def _payload(self, messages: List[dict], kwargs: Dict[str, Any], stream: bool):
        request = ModelRequest.from_kwargs(messages, **kwargs)
        request.stream = stream
        request_id = str(uuid.uuid4())
        request.extra_headers = {**(request.extra_headers or {}), "Trace-Id": request_id}
        return build_payload(request, self.config), request_id

    # -- 非流式 -----------------------------------------------------------

    def _generate(
        self,
        messages: List[dict],
        kwargs: Dict[str, Any],
        normalize: Callable[[Any, str, float], _Result],
    ) -> _Result:
        litellm = _get_litellm()
        payload, request_id = self._payload(messages, kwargs, stream=False)
        fn = litellm.responses if self.config.protocol == PROTOCOL_RESPONSES else litellm.completion

        started = time.perf_counter()
        try:
            raw = fn(**payload)
            latency_ms = (time.perf_counter() - started) * 1000
            return normalize(raw, request_id, latency_ms)
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            error = _map_exception(exc, self.config)
            error.metadata.setdefault("request_id", request_id)
            self._log_error(error, request_id, latency_ms)
            raise error from exc

    async def _agenerate(
        self,
        messages: List[dict],
        kwargs: Dict[str, Any],
        normalize: Callable[[Any, str, float], _Result],
    ) -> _Result:
        litellm = _get_litellm()
        payload, request_id = self._payload(messages, kwargs, stream=False)
        fn = (
            litellm.aresponses
            if self.config.protocol == PROTOCOL_RESPONSES
            else litellm.acompletion
        )

        started = time.perf_counter()
        try:
            raw = await fn(**payload)
            latency_ms = (time.perf_counter() - started) * 1000
            return normalize(raw, request_id, latency_ms)
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            error = _map_exception(exc, self.config)
            error.metadata.setdefault("request_id", request_id)
            self._log_error(error, request_id, latency_ms)
            raise error from exc

    def generate(self, messages: List[dict], **kwargs: Any) -> ModelResponse:
        return self._generate(messages, kwargs, self._normalize)

    async def agenerate(self, messages: List[dict], **kwargs: Any) -> ModelResponse:
        return await self._agenerate(messages, kwargs, self._normalize)

    # -- 多结果（GRPO 等需要单 prompt 多 rollout 的场景） -------------------

    def generate_n(
        self, messages: List[dict], *, n: int = 1, **kwargs: Any
    ) -> List[ModelResponse]:
        """一次请求拿回 n 个候选结果，比循环调 ``generate`` n 次省请求数。

        依赖 provider 原生的 ``n`` 采样参数，目前只有 chat 协议（OpenAI-compatible）
        支持；其它协议下 litellm 会因为 ``drop_params=True`` 静默丢弃 ``n``，只拿到
        1 条结果，这里给出 warning 而不是报错。
        """
        if self.config.protocol != PROTOCOL_CHAT:
            logger.warning(
                "generate_n: protocol=%s 可能不支持 n 采样，实际结果数可能少于请求数",
                self.config.protocol,
            )

        return self._generate(messages, {**kwargs, "n": n}, self._normalize_all)

    async def agenerate_n(
        self, messages: List[dict], *, n: int = 1, **kwargs: Any
    ) -> List[ModelResponse]:
        """``generate_n`` 的异步版本。"""
        if self.config.protocol != PROTOCOL_CHAT:
            logger.warning(
                "agenerate_n: protocol=%s 可能不支持 n 采样，实际结果数可能少于请求数",
                self.config.protocol,
            )

        return await self._agenerate(messages, {**kwargs, "n": n}, self._normalize_all)

    # -- 流式 -------------------------------------------------------------


    def _chunk_events(self, chunk: Any, request_id: str) -> List[StreamEvent]:
        raw = None
        provider_fields = getattr(chunk, "provider_specific_fields", None)
        if isinstance(provider_fields, dict):
            from ..providers.gemini_gateway import RAW_PAYLOAD_KEY

            raw = provider_fields.get(RAW_PAYLOAD_KEY)

        target = raw if raw is not None else chunk
        normalizer = resolve_normalizer(
            target, protocol=self.config.protocol, provider=self.config.provider
        )
        try:
            events = normalizer.normalize_chunk(target, context=self._context())
        except NotImplementedError:
            return []
        for event in events:
            event.metadata.setdefault("request_id", request_id)
            event.metadata.setdefault("alias", self.config.alias)
        return events

    def stream(self, messages: List[dict], **kwargs: Any) -> Iterator[StreamEvent]:
        litellm = _get_litellm()
        payload, request_id = self._payload(messages, kwargs, stream=True)
        fn = litellm.responses if self.config.protocol == PROTOCOL_RESPONSES else litellm.completion

        started = time.perf_counter()
        try:
            for chunk in fn(**payload):
                for event in self._chunk_events(chunk, request_id):
                    yield event
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            error = _map_exception(exc, self.config)
            error.metadata.setdefault("request_id", request_id)
            self._log_error(error, request_id, latency_ms)
            raise error from exc

    async def astream(  # type: ignore[override]
        self, messages: List[dict], **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        litellm = _get_litellm()
        payload, request_id = self._payload(messages, kwargs, stream=True)
        fn = (
            litellm.aresponses
            if self.config.protocol == PROTOCOL_RESPONSES
            else litellm.acompletion
        )

        started = time.perf_counter()
        try:
            stream = await fn(**payload)
            async for chunk in stream:
                for event in self._chunk_events(chunk, request_id):
                    yield event
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            error = _map_exception(exc, self.config)
            error.metadata.setdefault("request_id", request_id)
            self._log_error(error, request_id, latency_ms)
            raise error from exc

    # -- 便捷方法 ---------------------------------------------------------

    def collect_stream(self, messages: List[dict], **kwargs: Any) -> ModelResponse:
        """跑完流式并聚合成一个 ModelResponse，便于和非流式统一处理。"""
        from ..response import ITEM_REASONING, ITEM_TEXT, OutputItem

        text_parts: List[str] = []
        reasoning_parts: List[str] = []
        finish_reason = None
        usage = None

        for event in self.stream(messages, **kwargs):
            if event.text:
                text_parts.append(event.text)
            if event.reasoning:
                reasoning_parts.append(event.reasoning)
            if event.type == EVENT_FINISH:
                finish_reason = event.finish_reason
            if event.type == EVENT_USAGE:
                usage = event.usage

        output = []
        if reasoning_parts:
            output.append(OutputItem(type=ITEM_REASONING, reasoning="".join(reasoning_parts)))
        if text_parts:
            output.append(OutputItem(type=ITEM_TEXT, text="".join(text_parts)))

        return ModelResponse(
            model=self.config.model,
            output=output,
            usage=usage,
            finish_reason=finish_reason,
            metadata={**self._context(), "alias": self.config.alias, "streamed": True},
        )

    # -- Embedding --------------------------------------------------------

    def embed(
        self,
        texts,
        *,
        batch_size: int = 32,
        timeout: Optional[float] = None,
        round_digits: Optional[int] = 5,
        **kwargs: Any,
    ) -> List[List[float]]:
        """文本向量化，走 ``litellm.embedding``。

        返回顺序与输入一致。任何一批失败都会抛统一异常，不会静默返回部分结果。
        """
        litellm = _get_litellm()

        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if not texts:
            return []

        base_params: Dict[str, Any] = {"model": self.config.litellm_model}
        base_params.update(self.config.connection_params())
        effective_timeout = timeout if timeout is not None else self.config.timeout
        if effective_timeout is not None:
            base_params["timeout"] = effective_timeout
        if self.config.num_retries:
            base_params["num_retries"] = self.config.num_retries
        base_params.update(kwargs)
        self.config.validate_connection_params(base_params)

        results: List[List[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            try:
                response = litellm.embedding(input=batch, **base_params)
            except Exception as exc:
                raise _map_exception(exc, self.config) from exc

            data = response.data if hasattr(response, "data") else response["data"]
            ordered = sorted(
                data,
                key=lambda item: (
                    item.get("index", 0) if isinstance(item, dict) else getattr(item, "index", 0)
                ),
            )
            for item in ordered:
                vector = item["embedding"] if isinstance(item, dict) else item.embedding
                if round_digits:
                    vector = [_round_sig(v, round_digits) for v in vector]
                results.append(vector)

        return results

    # -- PPL --------------------------------------------------------------

    def compute_ppl(
        self,
        conversations: List[dict],
        tokenizer,
        *,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[float]:
        """计算最后一轮 assistant 回复的 PPL。

        依赖 OpenAI-compatible ``/v1/completions`` 的 ``echo=True`` + ``logprobs``
        （vLLM 支持），取回全部 token logprob 后截取 assistant 段落。
        """
        litellm = _get_litellm()

        full_prompt = tokenizer.apply_chat_template(
            conversations, tokenize=False, add_generation_prompt=False
        )

        prefix_convs: List[dict] = []
        found_assistant = False
        for i in range(len(conversations) - 1, -1, -1):
            if conversations[i].get("role") == "assistant":
                prefix_convs = conversations[:i]
                found_assistant = True
                break

        if not found_assistant:
            logger.warning("no assistant turn found in conversations")
            return None

        # add_generation_prompt=True 会补上 assistant 头，
        # 使 prefix token 数与 full_prompt 中 assistant 内容起点对齐
        prefix_prompt = tokenizer.apply_chat_template(
            prefix_convs, tokenize=False, add_generation_prompt=True
        )

        prefix_len = len(tokenizer.encode(prefix_prompt, add_special_tokens=False))
        full_len = len(tokenizer.encode(full_prompt, add_special_tokens=False))
        assistant_len = full_len - prefix_len
        if assistant_len <= 0:
            logger.warning("assistant token length <= 0, skip")
            return None

        params: Dict[str, Any] = {
            "model": self.config.litellm_model,
            "prompt": full_prompt,
            "max_tokens": 0,
            "echo": True,
            "logprobs": 1,
        }
        params.update(self.config.connection_params())
        effective_timeout = timeout if timeout is not None else self.config.timeout
        if effective_timeout is not None:
            params["timeout"] = effective_timeout
        params.update(kwargs)
        self.config.validate_connection_params(params)

        try:
            response = litellm.text_completion(**params)
        except Exception as exc:
            raise _map_exception(exc, self.config) from exc

        data = response if isinstance(response, dict) else response.model_dump()
        try:
            token_logprobs = data["choices"][0]["logprobs"]["token_logprobs"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelResponseError(
                "completions response has no token_logprobs; "
                "the endpoint may not support echo+logprobs",
                model=self.config.model,
                provider=self.config.provider,
                protocol=self.config.protocol,
                original_exception=exc,
            ) from exc

        # 先按位置切片再过滤 None（BOS token 没有 logprob），避免偏移错位
        assistant_logprobs = [lp for lp in token_logprobs[-assistant_len:] if lp is not None]
        if not assistant_logprobs:
            logger.warning("empty assistant logprobs")
            return None

        avg_neg_logprob = -sum(assistant_logprobs) / len(assistant_logprobs)
        return round(math.exp(avg_neg_logprob), 5)


__all__ = ["LiteLLMAdapter"]
