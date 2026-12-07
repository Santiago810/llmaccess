# 配置教程

[返回 README](../README.md) · [English](configuration.en.md)

## 共用 YAML + 项目 .env

推荐把模型别名、地址和默认参数统一放在用户目录 `~/.llmaccess/config.yaml`，每个项目只在自己的 `.env` 中保存密钥。多个项目可以共用同一份模型配置，使用各自的凭据。

先执行 `llmaccess init`，再将生成的配置按需编辑为：

初始化只复制包内模板，已有文件不会被覆盖；POSIX 下新文件权限为 `0600`。安装或导入包不会自动写入用户目录，运行时也不会与模板合并配置。默认同时识别 `config.yaml` 和 `config.YAML`，两者同时存在时使用前者。

```yaml
# ~/.llmaccess/config.yaml
environment:
  API_BASE: https://gateway.example/v1
models:
  chat:
    model: your-chat-model
    api_base: ${API_BASE}
    api_key: ${LLM_API_KEY}
  translation:
    model: your-translation-model
    api_base: ${API_BASE}
    api_key: ${LLM_API_KEY}
    temperature: 0.2
```

在使用 llmaccess 的项目根目录创建 `.env`，填写实际密钥：

```dotenv
# your-project/.env
LLM_API_KEY=your-api-key
```

从该项目目录运行代码即可，无需 `export` 或调用 `load_dotenv()`：

```python
from llmaccess import ModelFactory

model = ModelFactory.create("translation")
response = model.generate([{"role": "user", "content": "将 hello 翻译成中文。"}])
print(response.text)
```

`.env` 从**进程当前工作目录**向父目录查找，只读取最近的一份；不会按 Python 脚本位置查找，也不会合并多份 `.env`。在 IDE、Notebook 或任务运行器里，请将工作目录设为项目目录。同名进程环境变量优先于 `.env`；切换项目凭据时也要检查已有的 `export`。

将 `.env` 加入项目 `.gitignore`。本仓库提供 [.env.example](../.env.example)，可复制为 `.env` 后填写；不要提交真实密钥。YAML 中保留变量引用即可共享配置。

不同服务商使用不同密钥时，在 YAML 中分别引用 `${OPENAI_API_KEY}`、`${ANTHROPIC_API_KEY}` 等变量，在项目 `.env` 中提供同名值。变量名需与引用完全一致，单独写 `api_key=...` 不会自动关联模型。

如果希望 YAML 也跟随项目，可显式选择项目配置：

```bash
llmaccess init --config .llmaccess/config.yaml
```

```dotenv
LLMACCESS_CONFIG=.llmaccess/config.yaml
LLM_API_KEY=your-api-key
```

相对配置路径按当前工作目录解析。默认只查找用户目录的 YAML；项目 `.llmaccess/config.yaml` 需要通过 `LLMACCESS_CONFIG` 或 `config_path` 指定。

### 可选：直接填写 YAML

非敏感的共用变量可以放入 YAML `environment`；它们仅参与本包配置解析，不会写入 `os.environ`。也支持直接填写 `api_key` 或在 `environment` 中保存密钥，但推荐沿用项目 `.env` 的分层方式。无鉴权的服务可以删除 `api_key` 字段。

显式 `env={...}` 会隔离 `.env` 和进程环境，仍保留 YAML `environment`。因此 `env={}` 不会读取项目密钥；需要隔离时应显式传入所有被引用的私密变量。

## 文件与优先级

- 以下文件选择顺序从高到低；模型配置和变量值的合并顺序从低到高，右侧覆盖左侧。
- 文件选择：显式 `config_path` → 进程环境的 `LLMACCESS_CONFIG` → `.env` 中的 `LLMACCESS_CONFIG` → 用户目录默认文件。
- 同一别名：用户 YAML → `LLMACCESS_MODEL_<alias>` 字段覆盖 → 调用时覆盖；未填写的可选字段使用 `ModelConfig` 默认值。
- 只读取选中的一份用户 YAML，不与包内模板合并；`LLMACCESS_MODEL_<alias>` 中的 extra 参数会与 YAML `extra_params` 深度合并。
- 变量值：YAML `environment` → 当前目录或父目录的 `.env` → 进程环境变量（包括 `export`）。
- 环境变量优先于文件：例如 `LLMACCESS_MODEL_oxygen_inside=api_base=https://gateway.example/v1` 可覆盖 YAML 地址；`${VAR}` 引用同样优先取环境变量值。
- `LLMACCESS_MODEL_<alias>` 是按字段覆盖，不是整体替换：规格里只写 `api_base=`，该别名的 `model`、`api_key`、`temperature`、`extra_params` 等字段全部保留 YAML 值。常见用法见[临时把已有别名指向本地部署](self-hosted.md#临时把已有别名指向本地部署)。
- YAML 里写死的 `api_base` 不会被同名进程变量自动覆盖。`export API_BASE=...` 只在 YAML 显式写成 `api_base: ${API_BASE}` 时才生效；要覆盖写死的值，用 `LLMACCESS_MODEL_<alias>`。
- 显式 `env={...}` 不读取 `.env` 和其它进程环境变量，但仍读取 YAML `environment`。
- 创建模型时要求 `api_base` 非空，缺失直接报错。未配置 `api_key` 时自动使用占位值 `unused`，无鉴权的自建服务和网关无需编造密钥；显式配置的 `api_key` 始终优先。这并非保证不发送 Authorization 头。查看配置、列出别名不需要凭据。
- `.env` 在配置解析时才读取，不修改 `os.environ`。YAML 中缺失的 `${VAR}` 会报配置错误。
- 显式指定的文件不存在会报错；默认文件不存在时只能使用 `LLMACCESS_MODEL_<alias>` 定义的别名，或通过 `ModelFactory.from_config()` 直接创建。

```bash
export LLMACCESS_CONFIG="/path/to/config.yaml"
llmaccess init --config /path/to/another-config.yaml
llmaccess aliases --config /path/to/config.yaml
```

```python
from llmaccess import ModelFactory

model = ModelFactory.create("chat", config_path="/path/to/config.yaml")
print(ModelFactory.available(config_path="/path/to/config.yaml"))
```

缓存按解析后的完整配置区分，更换模型、地址或密钥不会复用旧实例。
调用时覆盖参数或 `cache=False` 可绕过缓存；`ModelFactory.clear_cache()` 可清空缓存。


## 查看最新模型配置

从使用模型的项目目录运行：

```bash
llmaccess model list
llmaccess model list --config /path/to/config.yaml
llmaccess model list --show-secrets
```

命令以 YAML 输出所有已配置别名，包括仅由 `LLMACCESS_MODEL_<alias>` 定义的模型，按别名排序。每次执行都会重新读取配置文件、最近的项目 `.env` 和进程环境变量，沿用上述覆盖优先级，解析 `${VAR}`、补全地址，并展示 `ModelConfig` 默认参数与嵌套 `extra_params`；不会发起模型请求。查看列表时跳过模型 `api_key` 字段的解析和校验，因此缺少其引用的 `API_KEY` 等环境变量不会报警；实际加载和调用模型时仍按原规则校验。

`api_key` 字段始终从输出中移除，嵌套参数中的同名字段以及 `X-API-Key` 等 API 密钥字段也不展示，即使使用 `--show-secrets`。其它按字段名识别的密钥、令牌、认证头默认显示为 `***`，`--show-secrets` 可显示这些字段的完整值。未配置的其它可选字段显示为 `null`。某个模型存在缺失变量或无效参数时，该别名下显示 `error`，其它模型仍正常列出，命令退出码为 `1`；全部成功时为 `0`。只需查看别名、不解析变量时使用 `llmaccess aliases`。

## 字段与协议

| 字段 | 含义 |
|---|---|
| `model` | 服务商实际模型名，必填；支持 `${VAR}` 引用 |
| `provider` | LiteLLM 路由，默认 `openai`；也支持 `vllm`、`anthropic`、`gemini` 等 |
| `protocol` | `chat`（默认）、`responses`、`messages`、`gemini_native` |
| `api_base` / `api_key` | 地址、密钥；支持 `${VAR}` 引用；vLLM 密钥可省略 |
| `temperature` / `top_p` / `max_tokens` | 默认生成参数，须符合服务商要求 |
| `timeout` / `num_retries` | 超时秒数（默认 300）/ 传输层重试次数（默认 2） |
| `extra_params` | 透传参数映射，支持嵌套对象、列表和 `${VAR}` 引用；思考参数也走这里 |

## 额外 provider 参数

`extra_params` 是透传任意 provider 参数的统一入口。参数名和嵌套结构原样进入发给
LiteLLM 的调用，**不需要为每个新参数在 `ModelConfig` 上加字段**：

```yaml
models:
  glm:
    provider: openai
    protocol: chat
    model: GLM-5.3
    api_base: ${API_BASE}
    api_key: ${API_KEY}
    extra_params:
      reasoning_effort: low          # 顶层参数
      frequency_penalty: 0.3
      extra_body:                    # 嵌套路径按结构写
        chat_template_kwargs:
          enable_thinking: false
```

落点由配置里的结构本身决定：顶层键对应顶层参数，嵌套字典对应嵌套参数。
优先级和 `temperature` 等内建参数一致：单次调用传入的参数（含
`generate(msgs, reasoning_effort=...)` 这类未知 kwargs）优先于 config 里的
`extra_params`。

`LLMACCESS_MODEL_<alias>` 环境规格里不认识的键也会自动收进 `extra_params`
（`reasoning_effort=low` 即可），普通逗号分隔值保持字符串。覆盖嵌套参数可用
`extra_params.` 点路径，例如 `extra_params.extra_body.chat_template_kwargs.enable_thinking=true`；
这类值会按布尔、空值、数字或字符串解析，字符串可用成对引号保留。环境 extra
参数会与 YAML `extra_params` 深度合并。

`alias`、`model`、`provider`、`protocol` 是不同概念。新增 `translation` 别名不会自动切换
现有调用，也不会自动插入翻译提示词；调用处需选择该别名并自行提供任务 messages。

```yaml
models:
  translation:
    provider: openai
    protocol: chat
    model: ${TRANSLATION_MODEL}
    api_base: ${API_BASE}
    api_key: ${API_KEY}
  reasoning:
    provider: openai
    protocol: responses
    model: ${REASONING_MODEL}
    api_base: ${API_BASE}
    api_key: ${API_KEY}
    extra_params:
      reasoning:
        effort: high
```

`gemini_gateway` 专用于接受 Gemini 原生 body 的 `/v1/responses` 网关，
不是标准 OpenAI Responses API；普通 Gemini 接口使用 `provider: gemini`。




## 环境变量覆盖

推荐将模型规格写在 YAML `models` 中。需要临时用环境变量配置或覆盖别名时，
统一使用 `LLMACCESS_MODEL_<alias>`，例如别名 `translation` 对应
`LLMACCESS_MODEL_translation`。别名大小写需保持一致；`LLMACCESS_MODEL` 本身不是默认模型选择开关。
完整规格示例：

```bash
export LLMACCESS_MODEL_translation='provider=openai,protocol=chat,model=${TRANSLATION_MODEL},api_base=${API_BASE},api_key=${API_KEY}'
```

已有 YAML 别名可以只覆盖一个字段，例如：

```bash
export LLMACCESS_MODEL_translation='temperature=0.7'
```

其它字段保留 YAML 值；全新别名仍需提供 `model`。调用时传入的参数优先于环境规格。

逗号分隔的规格只适合简单值；嵌套叶子参数可用 `extra_params.` 点路径覆盖，
含逗号的值仍使用 YAML `extra_params`。
环境规格中未找到的变量保持原样，YAML 引用则严格检查。
