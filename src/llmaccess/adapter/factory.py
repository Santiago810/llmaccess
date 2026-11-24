"""ModelFactory：按 alias 创建 adapter。

业务层只需要知道 alias：

    model = ModelFactory.create("gemini3")
    response = model.generate(messages)
"""

import hashlib
import json
import threading
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from ..config import ModelConfig, list_aliases, load_model_config
from ..config_store import ConfigPath
from .base import ModelAdapter
from .litellm_adapter import LiteLLMAdapter

_lock = threading.Lock()
_cache: Dict[str, ModelAdapter] = {}

class ModelFactory:
    """按 alias 创建并缓存 ModelAdapter。"""

    @staticmethod
    def create(
        alias: str,
        *,
        env: Optional[Dict[str, str]] = None,
        config_path: Optional[ConfigPath] = None,
        cache: bool = True,
        **overrides: Any,
    ) -> ModelAdapter:
        """创建（或从缓存取）一个模型 adapter。

        Args:
            alias: 模型别名，如 ``gpt5`` / ``gemini3`` / ``qwen3.5``。
            env: 配置来源，默认 ``os.environ``。
            config_path: 自定义 YAML 配置路径，默认读取用户目录。
            cache: 是否复用已创建的实例。传了 overrides 时不走缓存。
            **overrides: 覆盖 ``ModelConfig`` 的字段，如 ``temperature=0.7``。
        """
        if overrides:
            cache = False

        config = load_model_config(alias, env=env, config_path=config_path, overrides=overrides)

        if cache:
            cache_key = hashlib.sha256(
                json.dumps(asdict(config), sort_keys=True, default=repr).encode('utf-8')
            ).hexdigest()
            with _lock:
                if cache_key in _cache:
                    return _cache[cache_key]

        adapter = LiteLLMAdapter(config)

        if cache:
            with _lock:
                _cache.setdefault(cache_key, adapter)
                return _cache[cache_key]
        return adapter

    @staticmethod
    def from_config(config: ModelConfig) -> ModelAdapter:
        """直接用一份配置创建 adapter，不走 alias 解析。"""
        return LiteLLMAdapter(config)

    @staticmethod
    def available(
        *,
        env: Optional[Dict[str, str]] = None,
        config_path: Optional[ConfigPath] = None,
    ) -> List[str]:
        """列出所有可用的 alias。"""
        return list_aliases(env=env, config_path=config_path)

    @staticmethod
    def clear_cache() -> None:
        """清空实例缓存（主要给测试用）。"""
        with _lock:
            _cache.clear()


def create_model(alias: str, **kwargs: Any) -> ModelAdapter:
    """``ModelFactory.create`` 的函数式简写。"""
    return ModelFactory.create(alias, **kwargs)


__all__ = ["ModelFactory", "create_model"]
