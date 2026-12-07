"""Model configuration with YAML aliases and environment overrides."""

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from .config_store import ConfigPath, read_configuration
from .exceptions import ModelConfigError

PROTOCOL_CHAT = 'chat'
PROTOCOL_RESPONSES = 'responses'
PROTOCOL_MESSAGES = 'messages'
PROTOCOL_GEMINI_NATIVE = 'gemini_native'
PROVIDER_GEMINI_GATEWAY = 'gemini_gateway'

VALID_PROTOCOLS = {
    PROTOCOL_CHAT,
    PROTOCOL_RESPONSES,
    PROTOCOL_MESSAGES,
    PROTOCOL_GEMINI_NATIVE,
}

_LITELLM_PREFIX = {
    'openai-compatible': 'openai',
    'openai_compatible': 'openai',
    'vllm': 'hosted_vllm',
}


@dataclass
class ModelConfig:
    """Resolved model settings, independent of their configuration source."""

    alias: str
    model: str
    provider: str = 'openai'
    protocol: str = PROTOCOL_CHAT
    api_base: Optional[str] = None
    api_key: Optional[str] = field(default=None, repr=False)
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    timeout: Optional[float] = 300.0
    num_retries: int = 2
    extra_params: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        for name in ('alias', 'model', 'provider', 'protocol'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ModelConfigError(f'{name} must be a nonempty string')
        if self.protocol not in VALID_PROTOCOLS:
            raise ModelConfigError(
                f'protocol must be one of {sorted(VALID_PROTOCOLS)}'
            )
        for name in ('api_base', 'api_key'):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise ModelConfigError(f'{name} must be a string or null')
        for name in ('temperature', 'top_p', 'timeout'):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ModelConfigError(f'{name} must be a finite number or null')
        for name in ('max_tokens', 'num_retries'):
            value = getattr(self, name)
            if value is None and name == 'max_tokens':
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ModelConfigError(f'{name} must be a nonnegative integer')
        if not isinstance(self.extra_params, dict):
            raise ModelConfigError('extra_params must be a mapping')
        _validate_mapping_keys(self.extra_params)

    @property
    def litellm_model(self) -> str:
        """LiteLLM routing identifier."""
        prefix = _LITELLM_PREFIX.get(self.provider, self.provider)
        return f'{prefix}/{self.model}'

    def connection_params(self) -> Dict[str, str]:
        """Supply a placeholder key for self-hosted endpoints.

        配了 ``api_base`` 说明指向自建服务或网关，那里是否校验密钥由用户决定；
        未配置密钥时补占位值，省得为无鉴权的服务编造一个。
        """
        api_key = self.api_key or 'unused'
        params = {}
        if self.api_base:
            params['api_base'] = self.api_base
        params['api_key'] = api_key
        return params

    def ensure_connectable(self) -> None:
        """创建 adapter 时校验连接参数，不把缺失值透传给 litellm。

        缺席的 ``api_base`` / ``api_key`` 会让 litellm 去读 ``OPENAI_BASE_URL``
        和 ``OPENAI_API_KEY``，把请求连同进程里的真密钥发往预料之外的地址。
        宁可在这里报错，也不让它去猜。
        """
        if not self.api_base:
            raise ModelConfigError(
                f'model alias {self.alias!r} requires a nonempty api_base for provider calls'
            )
        self.validate_connection_params(self.connection_params())

    def validate_connection_params(self, params: Mapping[str, Any]) -> None:
        """Reject overrides that blank out a connection parameter.

        也用于每次调用：``extra_params`` 能覆盖 ``api_base`` / ``api_key``，
        覆盖成空值同样会让 litellm 回退到进程环境变量。
        """
        for name in ('api_base', 'api_key'):
            if name not in params:
                continue
            value = params[name]
            if not isinstance(value, str) or not value.strip():
                raise ModelConfigError(f'{name} must be a nonempty string when provided')


_VAR_PATTERN = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_.]*)\}')
_ENV_PREFIX = 'LLMACCESS_MODEL_'
_SPEC_FIELDS = {name for name, definition in ModelConfig.__dataclass_fields__.items()
                if definition.init} - {'alias', 'extra_params'}


def _validate_mapping_keys(value: Any, ancestors=()) -> None:
    if not isinstance(value, (dict, list, tuple)):
        return
    if id(value) in ancestors or len(ancestors) >= 100:
        raise ModelConfigError('extra_params contains cyclic or deeply nested data')
    ancestors = (*ancestors, id(value))
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ModelConfigError('extra_params mapping keys must be strings')
        values = value.values()
    else:
        values = value
    for item in values:
        _validate_mapping_keys(item, ancestors)


def _interpolate(value: Any, env: Mapping[str, str], *, strict: bool = False) -> Any:
    def expand_string(text, variables=()):
        def replace_variable(match):
            name = match.group(1)
            if name in variables:
                raise ModelConfigError(f'cyclic environment reference involving {name!r}')
            if len(variables) >= 100:
                raise ModelConfigError('environment reference nesting is too deep')
            if name not in env:
                if strict:
                    raise ModelConfigError(f'environment variable {name!r} is not set')
                return match.group(0)
            replacement = env[name]
            if not isinstance(replacement, str):
                raise ModelConfigError(f'environment variable {name!r} must be a string')
            return expand_string(replacement, (*variables, name))

        return _VAR_PATTERN.sub(replace_variable, text)

    def expand_item(item, ancestors=frozenset()):
        if isinstance(item, (dict, list)):
            if id(item) in ancestors:
                raise ModelConfigError('cyclic YAML configuration structure')
            if len(ancestors) >= 100:
                raise ModelConfigError('YAML configuration nesting is too deep')
            nested = ancestors | {id(item)}
            if isinstance(item, dict):
                return {name: expand_item(child, nested) for name, child in item.items()}
            return [expand_item(child, nested) for child in item]
        return expand_string(item) if isinstance(item, str) else item

    return expand_item(value)


def _coerce(name: str, raw: Any) -> Any:
    if raw is None:
        return None
    try:
        if name in ('temperature', 'top_p', 'timeout'):
            if isinstance(raw, bool):
                raise ValueError
            return float(raw)
        if name in ('max_tokens', 'num_retries'):
            if isinstance(raw, bool) or isinstance(raw, float) and not raw.is_integer():
                raise ValueError
            return int(raw)
        if name in ('api_base', 'api_key') and not isinstance(raw, bool):
            # YAML 把不加引号的 `api_key: 1234` 解析成 int，纯数字密钥和端口号都很常见，
            # 不值得为此要求用户记住加引号。bool 和容器仍旧落到 __post_init__ 报错，
            # 否则 `api_key: true` 会静悄悄变成密钥 'True'。
            if isinstance(raw, (int, float)):
                return str(raw)
    except (ValueError, TypeError, OverflowError):
        raise ModelConfigError(f'invalid value for configuration field {name!r}') from None
    return raw


def _parse_extra_path_value(raw: str) -> Any:
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ('"', "'"):
        return raw[1:-1]
    lowered = raw.lower()
    if lowered in ('true', 'false'):
        return lowered == 'true'
    if raw in ('null', '~'):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _set_nested_extra(extra: Dict[str, Any], name: str, value: Any) -> None:
    path = name.split('.')[1:]
    if not path or any(not segment for segment in path):
        raise ModelConfigError(f'invalid extra_params path for model specification: {name!r}')
    target = extra
    for segment in path[:-1]:
        child = target.get(segment)
        if not isinstance(child, dict):
            child = {}
            target[segment] = child
        target = child
    target[path[-1]] = value


def _deep_merge(base: Any, override: Any) -> Any:
    if not isinstance(base, dict) or not isinstance(override, dict):
        return override
    merged = dict(base)
    for name, value in override.items():
        merged[name] = _deep_merge(merged.get(name), value)
    return merged


def _parse_spec_fields(alias: str, spec: str, env: Mapping[str, str], overrides=None) -> Dict[str, Any]:
    overrides = overrides or {}
    kwargs: Dict[str, Any] = {}
    extra: Dict[str, Any] = {}
    for chunk in spec.split(','):
        chunk = chunk.strip()
        if not chunk:
            continue
        if '=' not in chunk:
            raise ModelConfigError(f'invalid model specification for {alias!r}; expected key=value')
        name, raw = chunk.split('=', 1)
        name = name.strip()
        if name in overrides:
            continue
        value = _interpolate(raw.strip(), env)
        if name in _SPEC_FIELDS:
            kwargs[name] = _coerce(name, value)
        elif name.startswith('extra_params.'):
            _set_nested_extra(extra, name, _parse_extra_path_value(value))
        else:
            extra[name] = value
    kwargs.update(overrides)
    if extra and 'extra_params' not in kwargs:
        kwargs['extra_params'] = extra
    return kwargs


#: 未带协议的 api_base 的默认端口与路径（自部署 vLLM / OpenAI-compatible 的惯例）
_DEFAULT_HOST_PORT = 8000
_DEFAULT_HOST_PATH = '/v1'


def _normalize_api_base(value: str) -> str:
    """把 ``ip[:port][/path]`` 形式的 api_base 补全成完整 URL。

    自部署模型时往往只知道 IP 和端口，所以允许省略协议、端口和路径：

    - ``127.0.0.1``            -> ``http://127.0.0.1:8000/v1``
    - ``127.0.0.1:9000``       -> ``http://127.0.0.1:9000/v1``
    - ``127.0.0.1:9000/infer`` -> ``http://127.0.0.1:9000/infer``
    - ``[::1]:9000``           -> ``http://[::1]:9000/v1``

    已带 ``http://`` / ``https://`` 的值原样返回，不做任何猜测。
    """
    value = value.strip()
    if not value:
        return value
    if value.startswith(('http://', 'https://')):
        return value

    # 先切出 path，避免把默认端口插到路径后面（旧实现会得到 host/v1:8000/v1）
    host, separator, path = value.partition('/')
    path = f'{separator}{path}' if separator else ''

    # IPv6 字面量写成 [::1] 或 [::1]:9000，方括号内的冒号不是端口分隔符
    if host.startswith('['):
        address, _, port = host.rpartition(']')
        has_port = port.startswith(':')
    else:
        has_port = re.fullmatch(r'[^:]+:[0-9]+', host) is not None

    if not has_port:
        host = f'{host}:{_DEFAULT_HOST_PORT}'
    return f'http://{host}{path or _DEFAULT_HOST_PATH}'


def _build_yaml_config(alias: str, spec: Dict[str, Any], env: Mapping[str, str], overrides=None) -> ModelConfig:
    overrides = overrides or {}
    if set(spec) - (_SPEC_FIELDS | {'extra_params'}):
        raise ModelConfigError(f'unsupported configuration field for model alias {alias!r}')
    kwargs = {
        name: _coerce(name, _interpolate(value, env, strict=True))
        for name, value in spec.items()
        if (name in _SPEC_FIELDS or name == 'extra_params') and name not in overrides
    }
    kwargs.update(overrides)
    if kwargs.get('api_base') is not None:
        if not isinstance(kwargs['api_base'], str):
            raise ModelConfigError('api_base must be a string before URL transformation')
        kwargs['api_base'] = _normalize_api_base(kwargs['api_base'])
    if 'model' not in kwargs:
        raise ModelConfigError(f'model alias {alias!r} requires a model field')
    return ModelConfig(alias=alias, **kwargs)


def list_aliases(
    env: Optional[Mapping[str, str]] = None,
    *,
    config_path: Optional[ConfigPath] = None,
) -> list:
    """List configured aliases; listing does not require their credentials."""
    data, environment, _ = read_configuration(env, config_path)
    aliases = set(data.get('models', {}))
    aliases.update(name[len(_ENV_PREFIX):] for name in environment if name.startswith(_ENV_PREFIX))
    return sorted(aliases)


def load_model_config(
    alias: str,
    env: Optional[Mapping[str, str]] = None,
    *,
    config_path: Optional[ConfigPath] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> ModelConfig:
    """Resolve an alias with field-level environment and call-specific overrides."""
    if overrides and set(overrides) - (_SPEC_FIELDS | {'extra_params'}):
        raise ModelConfigError('unsupported model configuration override')
    data, environment, path = read_configuration(env, config_path)
    specification = environment.get(_ENV_PREFIX + alias)
    if specification:
        fields = _parse_spec_fields(alias, specification, environment, overrides)
        yaml_model = data.get('models', {}).get(alias, {})
        if (
            'extra_params' in fields
            and 'extra_params' in yaml_model
            and 'extra_params' not in (overrides or {})
        ):
            yaml_extra = _interpolate(yaml_model['extra_params'], environment, strict=True)
            fields['extra_params'] = _deep_merge(yaml_extra, fields['extra_params'])
        config = _build_yaml_config(alias, yaml_model, environment, fields)
    else:
        if alias not in data.get('models', {}):
            raise ModelConfigError(
                f'unknown model alias {alias!r}; add it under models in {path} '
                f'or set LLMACCESS_MODEL_{alias}'
            )
        config = _build_yaml_config(alias, data['models'][alias], environment, overrides)
    return config


__all__ = [
    'ModelConfig', 'load_model_config', 'list_aliases',
    'PROTOCOL_CHAT', 'PROTOCOL_RESPONSES', 'PROTOCOL_MESSAGES',
    'PROTOCOL_GEMINI_NATIVE', 'PROVIDER_GEMINI_GATEWAY', 'VALID_PROTOCOLS',
]
