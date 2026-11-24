"""自定义 provider：litellm 内置 provider 覆盖不到的端点。"""

from . import gemini_gateway


def register_all() -> None:
    """注册全部自定义 provider。由 adapter 在首次调用时触发。"""
    gemini_gateway.register()


__all__ = ["gemini_gateway", "register_all"]
