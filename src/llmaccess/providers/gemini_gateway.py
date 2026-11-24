"""Gemini-native payloads over a gateway responses endpoint.

Converts OpenAI-style messages and preserves native reasoning and usage data.
Use ``gemini_gateway`` only for gateways accepting Gemini bodies at /v1/responses.
"""

import json
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Tuple

import litellm
from litellm import CustomLLM
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
)
from litellm.types.utils import GenericStreamingChunk
from litellm.types.utils import ModelResponse as LiteLLMModelResponse

#: provider 名，与 config.PROVIDER_GEMINI_GATEWAY 保持一致
PROVIDER_NAME = "gemini_gateway"

#: 把原生响应挂到 litellm ModelResponse 的这个 hidden param 上，
#: adapter 取出后交给 GeminiNormalizer，避免 thought part 和 usageMetadata 丢失。
RAW_PAYLOAD_KEY = "gemini_gateway_raw"

#: Gemini 只认 user / model 两种角色
_ROLE_MAP = {
    "user": "user",
    "assistant": "model",
    "model": "model",
    "tool": "user",
    "function": "user",
}


def _content_to_parts(content: Any) -> List[dict]:
    """把 OpenAI message 的 content 转成 Gemini parts。"""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"text": content}] if content else []

    parts: List[dict] = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                if block:
                    parts.append({"text": block})
            elif isinstance(block, dict):
                block_type = block.get("type")
                if block_type in ("text", "input_text") and block.get("text"):
                    parts.append({"text": block["text"]})
                elif block_type in ("image_url", "input_image"):
                    url = block.get("image_url")
                    if isinstance(url, dict):
                        url = url.get("url")
                    if url:
                        parts.append({"fileData": {"fileUri": url}})
                elif block.get("text"):
                    parts.append({"text": block["text"]})
        return parts

    return [{"text": str(content)}]


def messages_to_gemini(messages: List[dict]) -> Tuple[List[dict], Optional[dict]]:
    """OpenAI 风格 messages -> ``(contents, systemInstruction)``。

    system 消息汇总进 ``systemInstruction``；连续同角色消息合并成一个 content，
    因为 Gemini 要求 user/model 交替。
    """
    system_parts: List[dict] = []
    contents: List[dict] = []

    for message in messages or []:
        if not isinstance(message, dict):
            continue

        role = message.get("role")

        # 已经是 Gemini 格式（历史调用方直接传 parts）就原样取用，
        # 否则按 OpenAI 的 content 转换
        if "parts" in message:
            parts = list(message["parts"] or [])
        else:
            parts = _content_to_parts(message.get("content"))

        if role in ("system", "developer"):
            system_parts.extend(parts)
            continue

        if not parts:
            continue

        gemini_role = _ROLE_MAP.get(role, "user")
        if contents and contents[-1]["role"] == gemini_role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": gemini_role, "parts": parts})

    system_instruction = {"parts": system_parts} if system_parts else None
    return contents, system_instruction


#: 这些 key 由 provider 自己处理，不透传进请求 body
_CONSUMED_PARAMS = {
    "stream",
    "stream_options",
    "num_retries",
    "max_retries",
    "extra_headers",
    "api_base",
    "api_key",
    "timeout",
}

#: OpenAI 参数名 -> Gemini generationConfig 参数名
_GENERATION_CONFIG_MAP = {
    "temperature": "temperature",
    "top_p": "topP",
    "top_k": "topK",
    "max_tokens": "maxOutputTokens",
    "max_completion_tokens": "maxOutputTokens",
    "max_output_tokens": "maxOutputTokens",
    "stop": "stopSequences",
    "response_format": "responseSchema",
}


def build_request_body(
    model: str, messages: List[dict], optional_params: Dict[str, Any]
) -> Dict[str, Any]:
    """拼出发给 ``/v1/responses`` 的 Gemini 原生 body。"""
    contents, system_instruction = messages_to_gemini(messages)

    body: Dict[str, Any] = {"model": model, "contents": contents}
    if system_instruction:
        body["systemInstruction"] = system_instruction

    generation_config: Dict[str, Any] = {}

    # 配置里显式给出的 generation_config（含 thinkingConfig）优先
    for key in ("generation_config", "generationConfig"):
        value = optional_params.get(key)
        if isinstance(value, dict):
            generation_config.update(value)

    for src, dst in _GENERATION_CONFIG_MAP.items():
        if src in optional_params and optional_params[src] is not None:
            generation_config.setdefault(dst, optional_params[src])

    if generation_config:
        body["generationConfig"] = generation_config

    if optional_params.get("tools"):
        body["tools"] = optional_params["tools"]

    # 其余未知参数透传，方便用到网关的新能力
    skip = (
        _CONSUMED_PARAMS
        | set(_GENERATION_CONFIG_MAP)
        | {"generation_config", "generationConfig", "tools"}
    )
    for key, value in optional_params.items():
        if key in skip or value is None:
            continue
        if key == "extra_body" and isinstance(value, dict):
            body.update(value)
        else:
            body[key] = value

    return body


def build_headers(api_key: Optional[str], extra: Optional[dict] = None) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra:
        headers.update(extra)
    return headers


def _endpoint(api_base: Optional[str]) -> str:
    """api_base 可能已经带 ``/responses``（历史 ``API_BASE_REQ`` 就是），
    也可能只到 ``/v1``。两种都支持。"""
    base = (api_base or "").rstrip("/")
    if not base:
        raise litellm.exceptions.BadRequestError(
            message="gemini_gateway requires api_base",
            model=PROVIDER_NAME,
            llm_provider=PROVIDER_NAME,
        )
    if base.endswith("/responses"):
        return base
    return base + "/responses"


def _to_litellm_response(
    payload: Dict[str, Any], model: str, model_response: LiteLLMModelResponse
) -> LiteLLMModelResponse:
    """填充 litellm 需要的 chat 结构，同时把原生 payload 挂到 hidden params。

    litellm 的类型系统要求返回 chat 形状，但那样会丢掉 thought part 与
    usageMetadata，所以原始 body 一并带出去由 GeminiNormalizer 解析。
    """
    text_parts: List[str] = []
    finish_reason = "stop"

    for candidate in payload.get("candidates") or []:
        for part in (candidate.get("content") or {}).get("parts") or []:
            if isinstance(part, dict) and part.get("text") and not part.get("thought"):
                text_parts.append(part["text"])
        if candidate.get("finishReason"):
            finish_reason = str(candidate["finishReason"]).lower()

    model_response.model = payload.get("modelVersion") or model
    if payload.get("responseId"):
        model_response.id = payload["responseId"]
    model_response.choices[0].message.content = "".join(text_parts)  # type: ignore[union-attr]
    model_response.choices[0].finish_reason = finish_reason  # type: ignore[union-attr]

    usage_meta = payload.get("usageMetadata") or {}
    if usage_meta:
        from litellm.types.utils import Usage as LiteLLMUsage

        model_response.usage = LiteLLMUsage(  # type: ignore[attr-defined]
            prompt_tokens=usage_meta.get("promptTokenCount") or 0,
            completion_tokens=usage_meta.get("candidatesTokenCount") or 0,
            total_tokens=usage_meta.get("totalTokenCount") or 0,
        )

    model_response._hidden_params[RAW_PAYLOAD_KEY] = payload
    return model_response


def _check_http_error(status_code: int, text: str, model: str) -> None:
    """把 HTTP 错误转成 litellm 异常，交由 adapter 统一映射。"""
    if status_code < 400:
        return
    if status_code == 429:
        raise litellm.exceptions.RateLimitError(
            message=text, model=model, llm_provider=PROVIDER_NAME
        )
    if status_code in (401, 403):
        raise litellm.exceptions.AuthenticationError(
            message=text, model=model, llm_provider=PROVIDER_NAME
        )
    if status_code >= 500:
        raise litellm.exceptions.InternalServerError(
            message=text, model=model, llm_provider=PROVIDER_NAME
        )
    raise litellm.exceptions.BadRequestError(
        message=text, model=model, llm_provider=PROVIDER_NAME
    )


def _iter_sse_payloads(lines) -> Iterator[Dict[str, Any]]:
    """从 SSE 流里解出 JSON payload。"""
    for line in lines:
        if not line:
            continue
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")
        line = line.strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            line = line[len("data:"):].strip()
        if not line or line == "[DONE]":
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def _payload_to_stream_chunk(payload: Dict[str, Any]) -> GenericStreamingChunk:
    text_parts: List[str] = []
    finish_reason = ""
    is_finished = False

    for candidate in payload.get("candidates") or []:
        for part in (candidate.get("content") or {}).get("parts") or []:
            if isinstance(part, dict) and part.get("text") and not part.get("thought"):
                text_parts.append(part["text"])
        if candidate.get("finishReason"):
            finish_reason = str(candidate["finishReason"]).lower()
            is_finished = True

    usage = None
    usage_meta = payload.get("usageMetadata") or {}
    if usage_meta:
        from litellm.types.llms.openai import ChatCompletionUsageBlock

        usage = ChatCompletionUsageBlock(
            prompt_tokens=usage_meta.get("promptTokenCount") or 0,
            completion_tokens=usage_meta.get("candidatesTokenCount") or 0,
            total_tokens=usage_meta.get("totalTokenCount") or 0,
        )

    return GenericStreamingChunk(
        text="".join(text_parts),
        tool_use=None,
        is_finished=is_finished,
        finish_reason=finish_reason,
        usage=usage,
        index=0,
        provider_specific_fields={RAW_PAYLOAD_KEY: payload},
    )


class GeminiGatewayLLM(CustomLLM):
    """通过 ``/v1/responses`` + Gemini 原生 body 访问网关上的 Gemini。"""

    def completion(  # type: ignore[override]
        self,
        model: str,
        messages: list,
        api_base: str,
        custom_prompt_dict: dict,
        model_response: LiteLLMModelResponse,
        print_verbose,
        encoding,
        api_key,
        logging_obj,
        optional_params: dict,
        acompletion=None,
        litellm_params=None,
        logger_fn=None,
        headers=None,
        timeout=None,
        client: Optional[HTTPHandler] = None,
        **kwargs,
    ) -> LiteLLMModelResponse:
        body = build_request_body(model, messages, optional_params or {})
        http_client = client or HTTPHandler(timeout=timeout)
        response = http_client.post(
            _endpoint(api_base),
            json=body,
            headers=build_headers(api_key, headers),
            timeout=timeout,
        )
        _check_http_error(response.status_code, response.text, model)
        return _to_litellm_response(response.json(), model, model_response)

    async def acompletion(  # type: ignore[override]
        self,
        model: str,
        messages: list,
        api_base: str,
        custom_prompt_dict: dict,
        model_response: LiteLLMModelResponse,
        print_verbose,
        encoding,
        api_key,
        logging_obj,
        optional_params: dict,
        acompletion=None,
        litellm_params=None,
        logger_fn=None,
        headers=None,
        timeout=None,
        client: Optional[AsyncHTTPHandler] = None,
        **kwargs,
    ) -> LiteLLMModelResponse:
        body = build_request_body(model, messages, optional_params or {})
        http_client = client or get_async_httpx_client(
            llm_provider=litellm.LlmProviders.CUSTOM_OPENAI
        )
        response = await http_client.post(
            _endpoint(api_base),
            json=body,
            headers=build_headers(api_key, headers),
            timeout=timeout,
        )
        _check_http_error(response.status_code, response.text, model)
        return _to_litellm_response(response.json(), model, model_response)

    def streaming(  # type: ignore[override]
        self,
        model: str,
        messages: list,
        api_base: str,
        custom_prompt_dict: dict,
        model_response: LiteLLMModelResponse,
        print_verbose,
        encoding,
        api_key,
        logging_obj,
        optional_params: dict,
        acompletion=None,
        litellm_params=None,
        logger_fn=None,
        headers=None,
        timeout=None,
        client: Optional[HTTPHandler] = None,
        **kwargs,
    ) -> Iterator[GenericStreamingChunk]:
        body = build_request_body(model, messages, optional_params or {})
        body["stream"] = True
        http_client = client or HTTPHandler(timeout=timeout)
        response = http_client.post(
            _endpoint(api_base),
            json=body,
            headers=build_headers(api_key, headers),
            timeout=timeout,
            stream=True,
        )
        _check_http_error(response.status_code, getattr(response, "text", ""), model)
        for payload in _iter_sse_payloads(response.iter_lines()):
            yield _payload_to_stream_chunk(payload)

    async def astreaming(  # type: ignore[override]
        self,
        model: str,
        messages: list,
        api_base: str,
        custom_prompt_dict: dict,
        model_response: LiteLLMModelResponse,
        print_verbose,
        encoding,
        api_key,
        logging_obj,
        optional_params: dict,
        acompletion=None,
        litellm_params=None,
        logger_fn=None,
        headers=None,
        timeout=None,
        client: Optional[AsyncHTTPHandler] = None,
        **kwargs,
    ) -> AsyncIterator[GenericStreamingChunk]:
        body = build_request_body(model, messages, optional_params or {})
        body["stream"] = True
        http_client = client or get_async_httpx_client(
            llm_provider=litellm.LlmProviders.CUSTOM_OPENAI
        )
        response = await http_client.post(
            _endpoint(api_base),
            json=body,
            headers=build_headers(api_key, headers),
            timeout=timeout,
            stream=True,
        )
        _check_http_error(response.status_code, getattr(response, "text", ""), model)
        async for line in response.aiter_lines():
            for payload in _iter_sse_payloads([line]):
                yield _payload_to_stream_chunk(payload)


gemini_gateway_handler = GeminiGatewayLLM()

_registered = False


def register() -> None:
    """把 provider 注册进 litellm。可重复调用。"""
    global _registered
    if _registered:
        return
    existing = {
        entry.get("provider")
        for entry in litellm.custom_provider_map
        if isinstance(entry, dict)
    }
    if PROVIDER_NAME not in existing:
        litellm.custom_provider_map = litellm.custom_provider_map + [
            {"provider": PROVIDER_NAME, "custom_handler": gemini_gateway_handler}
        ]
    _registered = True


__all__ = [
    "GeminiGatewayLLM",
    "gemini_gateway_handler",
    "register",
    "messages_to_gemini",
    "build_request_body",
    "PROVIDER_NAME",
    "RAW_PAYLOAD_KEY",
]
