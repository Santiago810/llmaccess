"""测试用的 provider 响应样例。

这些脱敏样例覆盖 OpenAI-compatible、Responses、Gemini 和 vLLM 的
响应结构，以确保 normalizer 可以处理不同协议的文本、思考和用量字段。
"""

# --- OpenAI Chat Completions（网关上的 Qwen3.5，带 reasoning_content）--------
CHAT_RESPONSE = {
    "id": "68e0b4fa13194027b88f25f1ccea643f",
    "created": 1789271590,
    "model": "qwen35-397b-a17b",
    "object": "chat.completion",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "logprobs": None,
            "message": {
                "role": "assistant",
                "content": "4",
                "reasoning_content": "Thinking Process:\n\n1. Calculate 2+2 = 4",
                "tool_calls": None,
            },
        }
    ],
    "usage": {
        "prompt_tokens": 16,
        "completion_tokens": 156,
        "total_tokens": 172,
        "completion_tokens_details": {"reasoning_tokens": 152, "text_tokens": 4},
        "prompt_tokens_details": None,
    },
}

# --- 同一 CHAT_RESPONSE，但带 n=3 采样的多个 choice（GRPO 多结果场景）---------
CHAT_RESPONSE_MULTI = {
    **CHAT_RESPONSE,
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "logprobs": None,
            "message": {"role": "assistant", "content": "4", "tool_calls": None},
        },
        {
            "index": 1,
            "finish_reason": "stop",
            "logprobs": None,
            "message": {"role": "assistant", "content": "four", "tool_calls": None},
        },
        {
            "index": 2,
            "finish_reason": "stop",
            "logprobs": None,
            "message": {"role": "assistant", "content": "4", "tool_calls": None},
        },
    ],
}

# --- vLLM（OpenAI-compatible，思考内容以 <think> 标签内联）-------------------
VLLM_RESPONSE = {
    "id": "cmpl-vllm-1",
    "model": "mt-trans",
    "object": "chat.completion",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "<think>user wants a translation</think>Chaussures rouges",
            },
        }
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 9, "total_tokens": 21},
}

# --- 工具调用 ---------------------------------------------------------------
CHAT_TOOL_CALL_RESPONSE = {
    "id": "chatcmpl-tool",
    "model": "gpt-4o",
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"SH"}'},
                    }
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52},
}

# --- OpenAI Responses（网关上的 GPT-5.5）------------------------------------
RESPONSES_RESPONSE = {
    "id": "resp_022a3b9e96ed278f006aa61f3236dc81",
    "created_at": 1789271600,
    "model": "gpt-5.5",
    "object": "response",
    "status": "completed",
    "output": [
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [
                {
                    "type": "output_text",
                    "text": "pong",
                    "annotations": [],
                    "logprobs": [],
                }
            ],
        }
    ],
    "usage": {
        "input_tokens": 8,
        "input_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 0},
        "output_tokens": 5,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 13,
    },
}

#: 带 reasoning item 的 Responses 响应
RESPONSES_WITH_REASONING = {
    "id": "resp_reasoning",
    "model": "gpt-5.5",
    "status": "completed",
    "output": [
        {
            "id": "rs_1",
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "Consider 2+2."}],
        },
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "4"}],
        },
    ],
    "usage": {
        "input_tokens": 20,
        "output_tokens": 100,
        "output_tokens_details": {"reasoning_tokens": 96},
        "total_tokens": 120,
    },
}

# --- Anthropic Messages -----------------------------------------------------
ANTHROPIC_RESPONSE = {
    "id": "msg_01XYZ",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-20250514",
    "content": [
        {"type": "thinking", "thinking": "The user asks for a greeting."},
        {"type": "text", "text": "Hello!"},
    ],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {
        "input_tokens": 25,
        "output_tokens": 8,
        "cache_read_input_tokens": 10,
        "cache_creation_input_tokens": 0,
    },
}

# --- Gemini GenerateContent（网关 /v1/responses 返回的原生结构）--------------
GEMINI_RESPONSE = {
    "candidates": [
        {
            "content": {
                "role": "model",
                "parts": [
                    {"text": "**My Cognitive Flow**: 2+2 is 4.", "thought": True},
                    {
                        "text": "4",
                        "thoughtSignature": "AY89a1+jeiqAqoIYn+HMRidYQtuiViI77Ew",
                    },
                ],
            },
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 4,
        "candidatesTokenCount": 1,
        "totalTokenCount": 92,
        "thoughtsTokenCount": 87,
        "trafficType": "ON_DEMAND",
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 4}],
    },
    "modelVersion": "gemini-3.1-pro-preview",
    "createTime": "2026-09-13T03:54:40.837376Z",
    "responseId": "gB6maoCOM7qh7PkPw4KKsQc",
}

#: 内容被安全策略拦截：没有 candidates，只有 promptFeedback
GEMINI_BLOCKED_RESPONSE = {
    "promptFeedback": {"blockReason": "SAFETY"},
    "usageMetadata": {"promptTokenCount": 10, "totalTokenCount": 10},
}

# --- 网关把错误包在 HTTP 200 里 ---------------------------------------------
GATEWAY_RATE_LIMIT = {
    "error": {
        "cause": "",
        "code": 429,
        "message": "rate limit exceeded",
        "status": "RESOURCE_EXHAUSTED",
    },
    "requestId": "1789271581246ae357d6f038f4a6e897",
    "result": None,
}

GATEWAY_BAD_REQUEST = {
    "error": {
        "cause": '{"error":{"message":"Unsupported value: reasoning_effort"}}',
        "code": 400,
        "message": "模型服务调用失败",
        "status": "FAILED_RESPONSE",
    },
    "result": None,
}

GATEWAY_AUTH_ERROR = {
    "error": {"code": 401, "message": "invalid api key", "status": "UNAUTHENTICATED"}
}

GATEWAY_SERVER_ERROR = {
    "error": {"code": 503, "message": "upstream unavailable", "status": "UNAVAILABLE"}
}

# --- 流式 chunk -------------------------------------------------------------
CHAT_STREAM_CHUNKS = [
    {
        "id": "c1",
        "model": "qwen35-397b-a17b",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}],
    },
    {
        "id": "c1",
        "model": "qwen35-397b-a17b",
        "choices": [{"index": 0, "delta": {"reasoning_content": "counting..."}}],
    },
    {
        "id": "c1",
        "model": "qwen35-397b-a17b",
        "choices": [{"index": 0, "delta": {"content": "1, 2"}}],
    },
    {
        "id": "c1",
        "model": "qwen35-397b-a17b",
        "choices": [{"index": 0, "delta": {"content": ", 3"}}],
    },
    {
        "id": "c1",
        "model": "qwen35-397b-a17b",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    },
    {
        "id": "c1",
        "model": "qwen35-397b-a17b",
        "choices": [],
        "usage": {"prompt_tokens": 25, "completion_tokens": 14, "total_tokens": 39},
    },
]

RESPONSES_STREAM_CHUNKS = [
    {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}},
    {"type": "response.reasoning_summary_text.delta", "delta": "thinking"},
    {"type": "response.output_text.delta", "delta": "1, 2"},
    {"type": "response.output_text.delta", "delta": ", 3"},
    {
        "type": "response.completed",
        "response": {
            "id": "resp_1",
            "status": "completed",
            "usage": {"input_tokens": 19, "output_tokens": 17, "total_tokens": 36},
        },
    },
]

GEMINI_STREAM_CHUNKS = [
    {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": "thinking", "thought": True}]}}
        ]
    },
    {"candidates": [{"content": {"role": "model", "parts": [{"text": "1, 2"}]}}]},
    {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": ", 3"}]}, "finishReason": "STOP"}
        ],
        "usageMetadata": {
            "promptTokenCount": 13,
            "candidatesTokenCount": 8,
            "totalTokenCount": 21,
        },
    },
]

ANTHROPIC_STREAM_CHUNKS = [
    {"type": "message_start", "message": {"id": "msg_1", "model": "claude-sonnet-4"}},
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "thinking_delta", "thinking": "thinking"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "1, 2"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": ", 3"},
    },
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn"},
        "usage": {"input_tokens": 10, "output_tokens": 7},
    },
]
