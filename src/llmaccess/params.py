"""把统一的请求参数翻译成各 provider / protocol 需要的形式。

只处理各协议之间确实不同的字段（``max_tokens`` vs ``max_output_tokens``、
``messages`` vs ``input``）。provider 专有参数——思考开关、``reasoning_effort``、
``thinkingConfig`` 等——不在这里按模型名猜测，一律由配置里的 ``extra_params``
原样下发，详见 README「额外 provider 参数」。
"""

from copy import deepcopy
from dataclasses import replace
from typing import Any, Dict

from .config import (
    PROTOCOL_CHAT,
    PROTOCOL_RESPONSES,
    ModelConfig,
)
from .request import ModelRequest


def build_call_params(req: ModelRequest, config: ModelConfig) -> Dict[str, Any]:
    """构造传给 litellm 的关键字参数。

    只包含显式给出的字段——不给 provider 塞它不认识的默认值（历史实现总是发
    ``temperature``，导致 GPT 系列必须再手动 ``del``）。
    """
    model_config = config if req.model is None else replace(config, model=req.model)
    params: Dict[str, Any] = {"model": model_config.litellm_model}

    params.update(config.connection_params())

    timeout = req.timeout if req.timeout is not None else config.timeout
    if timeout is not None:
        params["timeout"] = timeout

    temperature = req.temperature if req.temperature is not None else config.temperature
    if temperature is not None:
        params["temperature"] = temperature

    top_p = req.top_p if req.top_p is not None else config.top_p
    if top_p is not None:
        params["top_p"] = top_p

    max_tokens = req.max_tokens if req.max_tokens is not None else config.max_tokens
    if max_tokens is not None:
        # Responses API 用 max_output_tokens
        if config.protocol == PROTOCOL_RESPONSES:
            params["max_output_tokens"] = max_tokens
        else:
            params["max_tokens"] = max_tokens

    if req.tools:
        params["tools"] = req.tools
    if req.tool_choice is not None:
        params["tool_choice"] = req.tool_choice

    if config.num_retries:
        params["num_retries"] = config.num_retries

    # config 里的固定参数打底，单次调用的 extra_params 可以覆盖。
    # 任意 provider 参数（reasoning_effort、thinkingConfig、frequency_penalty、
    # 嵌套的 extra_body 等）都走这里透传，不需要在 ModelConfig 上为每个参数加字段。
    params.update(deepcopy(config.extra_params))
    params.update(deepcopy(req.extra_params))

    if req.extra_headers:
        params["extra_headers"] = {**params.get("extra_headers", {}), **req.extra_headers}

    if req.extra_body:
        merged = {**params.get("extra_body", {}), **req.extra_body}
        params["extra_body"] = merged

    config.validate_connection_params(params)
    return params


def build_payload(req: ModelRequest, config: ModelConfig) -> Dict[str, Any]:
    """构造完整调用参数，包含 messages / input。

    Responses 协议用 ``input``，其余用 ``messages``。
    """
    params = build_call_params(req, config)
    if config.protocol == PROTOCOL_RESPONSES:
        params["input"] = req.messages
    else:
        params["messages"] = req.messages
    if req.stream:
        params["stream"] = True
        if config.protocol == PROTOCOL_CHAT:
            # 让 chat 流式在末尾带上 usage
            params.setdefault("stream_options", {"include_usage": True})
    return params


__all__ = ["build_call_params", "build_payload"]
