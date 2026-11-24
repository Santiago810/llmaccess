# 自部署与临时切换地址

[返回 README](../README.md) · [English](self-hosted.en.md)

## api_base 自动补全

`api_base` 可以只写 IP 和端口，省略的部分会自动补全，对所有别名生效，
YAML、环境变量和调用参数覆盖均按此规则处理：

| `api_base` 输入 | 最终地址 |
| --- | --- |
| `127.0.0.1` | `http://127.0.0.1:8000/v1`（默认端口 8000、默认路径 `/v1`） |
| `127.0.0.1:9000` | `http://127.0.0.1:9000/v1` |
| `127.0.0.1:9000/infer` | `http://127.0.0.1:9000/infer`（显式路径保留） |
| `[::1]:9000` | `http://[::1]:9000/v1`（IPv6 需加方括号；YAML 里要用引号） |
| `http://127.0.0.1:8000/v1` | 原样保留 |
| `https://example.test/v1` | 原样保留 |

已带 `http://` / `https://` 的值原样保留，不会追加端口或 `/v1`。

## 临时把已有别名指向本地部署

在本机或测试机部署了同一个模型（例如 `glm` 对应的 GLM-5.3）时，不需要改配置文件，
也不需要新建别名：用 `LLMACCESS_MODEL_<alias>` 只覆盖 `api_base` 一个字段即可，
其余字段继续复用 YAML 里的请求参数。

```bash
export LLMACCESS_MODEL_glm='api_base=10.11.11.11'
```

以如下配置为例：

```yaml
models:
  glm:
    model: GLM-5.3
    api_base: https://gateway.example/v1
    api_key: ${LLM_API_KEY}
    temperature: 0.05
    extra_params:
      reasoning_effort: low
```

| `LLMACCESS_MODEL_glm` | 解析出的 `api_base` |
| --- | --- |
| 未设置 | `https://gateway.example/v1`（YAML 原值） |
| `api_base=10.11.11.11` | `http://10.11.11.11:8000/v1` |
| `api_base=10.11.11.11:9000` | `http://10.11.11.11:9000/v1` |
| `api_base=http://10.11.11.11:8080/v1` | 原样保留 |

以上四种情况下，`model`、`api_key`、`temperature` 和 `extra_params.reasoning_effort`
都保持 YAML 的值不变，端口和路径的补全规则同上表。取消覆盖用 `unset LLMACCESS_MODEL_glm`。

需要同时改别的字段时，用逗号分隔，例如 `api_base=10.11.11.11,temperature=0`。
但注意 `extra_params` 是整体替换：一旦规格里出现 `reasoning_effort=high` 这类
`extra_params` 中的键，YAML 里原有的 `extra_params` 会被整个丢弃，
需要保留的键必须在规格里重新写一遍。只覆盖 `api_base` 则不受影响。

## 免密 vLLM / 自部署模型

`provider: vllm`（或 `hosted_vllm`）默认不需要真实密钥。在 `~/.llmaccess/config.yaml` 中直接配置：

```yaml
models:
  local_vllm:
    provider: vllm
    model: your-served-model
    api_base: 127.0.0.1:8000     # 等价于 http://127.0.0.1:8000/v1
```

```python
from llmaccess import ModelFactory

model = ModelFactory.create("local_vllm")
response = model.generate([{"role": "user", "content": "你好"}])
print(response.text)
```

请将别名、模型名和地址换成服务实际值。无需填写 `api_key` 或设置密钥环境变量；
已有配置中的 `api_key: ${API_KEY}` 可删除。客户端未配置密钥时传递 SDK 占位值 `unused`，
并非保证不发送 Authorization 头。启用鉴权的服务仍可显式配置 `api_key`。
需要临时配置鉴权时可设置 `LLMACCESS_MODEL_<alias>=api_key=your-key`。
