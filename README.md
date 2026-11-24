# llmaccess

中文 | [English](README.en.md)

基于 LiteLLM 的统一 Python 模型客户端。通过模型别名调用不同服务，使用一致的 messages 和返回对象，支持同步、异步、流式输出、思考内容和向量。

## 快速上手

### 1. 安装

需要 Python 3.10+。下载或克隆本仓库后，在仓库目录执行：

```bash
python -m pip install .
llmaccess init
```

### 2. 共用配置放 YAML，私密密钥放项目 .env

编辑初始化生成的 `~/.llmaccess/config.yaml`，替换为服务实际提供的模型名和地址：

```yaml
models:
  chat:
    model: your-chat-model
    api_base: https://gateway.example/v1
    api_key: ${LLM_API_KEY}
```

这份 YAML 可供多个项目共用。在**使用 llmaccess 的项目根目录**创建 `.env`，填写密钥：

```dotenv
LLM_API_KEY=your-api-key
```

将 `.env` 加入项目 `.gitignore`；可参考 [.env.example](.env.example)。每个项目使用自己的密钥，共用 YAML 保留 `${LLM_API_KEY}` 引用。无鉴权的自部署服务可删除 `api_key` 字段。

### 3. 发起第一次请求

将下面代码保存为项目中的 `example.py`：

```python
from llmaccess import ModelFactory

model = ModelFactory.create("chat")
response = model.generate([{"role": "user", "content": "你好！"}])
print(response.text)
```

从项目根目录运行：

```bash
python example.py
```

`.env` 会自动读取，无需 `export` 或调用 `load_dotenv()`。查找从当前工作目录开始，向父目录读取最近的一份 `.env`；同名进程环境变量优先。

更换模型时，在 YAML 中添加别名，代码里改为 `ModelFactory.create("你的别名")` 即可。`llmaccess aliases` 可查看已配置的别名；`llmaccess model list` 展示合并 YAML、项目 `.env` 和进程环境变量后的最新模型配置，不展示 `api_key` 字段，其它凭据默认脱敏。

## 按需阅读

- [配置教程](docs/configuration.md)：两层配置、多模型、多密钥、配置路径、优先级与协议参数。
- [异步与流式](docs/streaming.md)：统一返回对象、调用参数、同步流式和异步请求。
- [思考、向量和异常](docs/advanced.md)：思考参数、向量模型和错误处理。
- [自部署与临时切换地址](docs/self-hosted.md)：vLLM、地址补全和环境变量覆盖。
- [常见问题](docs/troubleshooting.md)：命令、配置和请求问题排查。
- [开发与发布](docs/development.md)：项目结构、扩展接口和测试。
