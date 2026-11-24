# 扩展与开发

[返回 README](../README.md) · [English](development.en.md)

## 本地安装

建议使用虚拟环境。在仓库目录执行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
llmaccess --version
```

Windows 使用 `.venv\Scripts\activate` 激活环境。导入名和命令名均为 `llmaccess`，也可通过 `python -m llmaccess` 运行命令。

## 项目结构与扩展

```text
src/llmaccess/
  config.py / config_store.py    配置解析与文件读取
  config_template.yaml          初始化时复制的配置示例模板
  adapter/                      LiteLLM 调用与统一接口
  normalizer/                   响应结构探测与归一化
  providers/gemini_gateway.py    自定义网关协议
  cli.py                        配置初始化与别名查询
tests/                          离线测试与可选集成测试
```

新模型优先通过 YAML 接入。特殊端点可参考 `GeminiGatewayLLM` 实现 LiteLLM `CustomLLM`。
自定义响应解析可继承 `ResponseNormalizer`，调用
`register_normalizer(instance, provider="my-provider")` 注册。
解析优先参考实际响应结构，协议作为回退；明确注册的 provider normalizer 优先。

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m build
```

默认测试不调用真实模型。集成测试会产生实际 API 请求和费用，需先配置测试使用的别名：

```bash
LLMACCESS_RUN_INTEGRATION=1 python -m pytest tests/test_integration.py -v
```

## 许可证与发布

项目采用 MIT，包元数据已声明 `MIT`；许可证正文仍需补入根目录 `LICENSE`。
尚未上传 PyPI。公开发布前请确认代码和脱敏样例的授权、补齐许可证文件、确认 PyPI
项目名是否可用，并核查生成的 `dist/`。
本仓库默认地址包含实际环境预设；公开发布前请检查内部地址和模型名是否应替换为公开示例。
`python -m build` 生成 wheel 和源码包，上传步骤由维护者单独执行。
