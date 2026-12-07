# Configuration tutorial

[Back to README](../README.en.md) · [中文](configuration.md)

## Shared YAML + project .env

Keep model aliases, endpoints and defaults in `~/.llmaccess/config.yaml`. Store private API keys in each project's `.env`. Projects can reuse the same model settings with different credentials.

Run `llmaccess init`, then edit the generated configuration:

Initialization copies the bundled template without overwriting existing files; new files use mode `0600` on POSIX. Installing or importing the package does not write to the home directory, and runtime configuration is never merged with the template. Both `config.yaml` and `config.YAML` are recognized; the lowercase name wins when both exist.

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

Create `.env` at the root of the project using llmaccess and fill in your key:

```dotenv
# your-project/.env
LLM_API_KEY=your-api-key
```

Run from that project directory. No `export` or `load_dotenv()` call is needed:

```python
from llmaccess import ModelFactory

model = ModelFactory.create("translation")
response = model.generate([{"role": "user", "content": "Translate hello into Chinese."}])
print(response.text)
```

The search starts at the **process working directory** and walks up to find the nearest `.env`. It reads only that file, without merging other `.env` files, and does not search relative to the Python script. Set your IDE, notebook or task runner's working directory to the project directory. Process variables override values in `.env`; check existing exports when switching credentials.

Add `.env` to your project's `.gitignore`. This repository includes [.env.example](../.env.example); copy it to `.env` and fill in your key. Keep real keys out of Git and leave variable references in shared YAML.

For different providers, reference variables such as `${OPENAI_API_KEY}` and `${ANTHROPIC_API_KEY}` in YAML and supply matching values in the project `.env`. Names must match exactly; a bare `api_key=...` entry does not automatically bind to a model.

To keep YAML inside a project as well, select it explicitly:

```bash
llmaccess init --config .llmaccess/config.yaml
```

```dotenv
LLMACCESS_CONFIG=.llmaccess/config.yaml
LLM_API_KEY=your-api-key
```

Relative configuration paths resolve from the working directory. By default, only the home-directory YAML is searched; a project `.llmaccess/config.yaml` requires `LLMACCESS_CONFIG` or `config_path`.

### Optional: direct YAML values

Use YAML `environment` for non-secret shared variables. They are used only by this package's configuration resolver and do not change `os.environ`. Literal keys in `api_key` or `environment` are supported, but project `.env` files are the recommended approach. Omit `api_key` for an unauthenticated endpoint.

Explicit `env={...}` isolates `.env` and process variables while retaining YAML `environment`. Thus `env={}` will not read project credentials; provide all referenced private variables explicitly when isolating configuration.

## Location and precedence

- File selection below is highest-priority first; model and variable merges run lowest-priority first, with values on the right overriding those on the left.
- File selection: explicit `config_path` → process `LLMACCESS_CONFIG` → `.env` `LLMACCESS_CONFIG` → default home-directory file.
- Model configuration: user YAML → `LLMACCESS_MODEL_<alias>` field overrides → call-specific overrides. Omitted optional fields use `ModelConfig` defaults.
- Only the selected user YAML is loaded; it is not merged with the bundled template. Extra parameters from `LLMACCESS_MODEL_<alias>` deep-merge with YAML `extra_params`.
- Variable values: YAML `environment` → `.env` in the working directory or its ancestors → process environment (including `export`).
- Environment overrides files: for example, `LLMACCESS_MODEL_oxygen_inside=api_base=https://gateway.example/v1` overrides the YAML endpoint; `${VAR}` references also prefer environment values.
- `LLMACCESS_MODEL_<alias>` overrides by field rather than replacing the alias: a specification containing only `api_base=` leaves that alias's `model`, `api_key`, `temperature` and `extra_params` at their YAML values. See [Pointing an existing alias at a local deployment](self-hosted.en.md#pointing-an-existing-alias-at-a-local-deployment).
- An `api_base` hard-coded in YAML is not overridden automatically by a process variable of a similar name. `export API_BASE=...` only takes effect where the YAML says `api_base: ${API_BASE}`; to override a hard-coded value, use `LLMACCESS_MODEL_<alias>`.
- Explicit `env={...}` isolates resolution from `.env` and other process variables, while still reading YAML `environment`.
- Creating a model requires a resolved `api_base`; a missing one raises immediately. When no `api_key` is configured, the placeholder `unused` is supplied, so unauthenticated self-hosted servers and gateways need no invented key; an explicitly configured `api_key` always wins. This does not guarantee that no Authorization header is sent. Configuration inspection and alias listing do not require credentials.
- `.env` is read lazily without changing `os.environ`. Missing `${VAR}` references in YAML raise configuration errors.
- An explicitly selected missing file is an error. Without the default file, use aliases defined by `LLMACCESS_MODEL_<alias>` or construct settings with `ModelFactory.from_config()`.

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

Caching distinguishes complete resolved configurations: changing the model,
endpoint or key does not reuse stale adapters. Overrides or `cache=False` bypass
caching; `ModelFactory.clear_cache()` clears existing instances.


## Inspect current model settings

Run from the project directory that uses the models:

```bash
llmaccess model list
llmaccess model list --config /path/to/config.yaml
llmaccess model list --show-secrets
```

The command prints YAML for every configured alias in sorted order, including models defined only by `LLMACCESS_MODEL_<alias>`. Each invocation rereads the configuration file, nearest project `.env`, and process variables using the precedence above. It resolves `${VAR}` references, normalizes endpoints, and includes `ModelConfig` defaults and nested `extra_params`, without making model requests. Listings skip resolution and validation of the model's `api_key` field, so missing variables referenced by that field, such as `API_KEY`, do not produce errors. Loading and calling models retain their existing validation.

API key fields are always omitted, including nested `api_key` fields and headers such as `X-API-Key`, even with `--show-secrets`. Other credentials, tokens, and authorization headers identified by field names are shown as `***` by default. Use `--show-secrets` to display those other fields in full. Other unset optional fields appear as `null`. If a model has a missing variable or invalid parameter, its entry contains `error`; other models are still listed and the exit code is `1`. Successful listings return `0`. Use `llmaccess aliases` to list aliases without resolving variables.

## Fields and protocols

| Field | Meaning |
|---|---|
| `model` | Actual provider model name; required; supports `${VAR}` references |
| `provider` | LiteLLM routing name, default `openai`; also supports `vllm`, `anthropic`, `gemini`, etc. |
| `protocol` | `chat` (default), `responses`, `messages`, `gemini_native` |
| `api_base` / `api_key` | Endpoint and key; supports `${VAR}` references; keys are optional for vLLM |
| `temperature` / `top_p` / `max_tokens` | Generation defaults, subject to provider support |
| `timeout` / `num_retries` | Timeout seconds (default 300) / transport retries (default 2) |
| `extra_params` | Additional parameters, including nested mappings, lists and `${VAR}` references; reasoning settings go here too |

## Extra provider parameters

`extra_params` is the single entry point for forwarding arbitrary provider
parameters. Names and nested structure are passed through verbatim to the
LiteLLM call, so **no new field on `ModelConfig` is needed per parameter**:

```yaml
models:
  glm:
    provider: openai
    protocol: chat
    model: GLM-5.3
    api_base: ${API_BASE}
    api_key: ${API_KEY}
    extra_params:
      reasoning_effort: low          # top-level parameter
      frequency_penalty: 0.3
      extra_body:                    # nested paths mirror the structure
        chat_template_kwargs:
          enable_thinking: false
```

Placement is decided by the structure in the config itself: top-level keys map to
top-level parameters, nested mappings to nested parameters. Precedence matches
built-in parameters such as `temperature`: per-call arguments (including unknown
kwargs like `generate(msgs, reasoning_effort=...)`) override the config's
`extra_params`.

Unrecognised keys in a `LLMACCESS_MODEL_<alias>` spec are also collected into
`extra_params` (`reasoning_effort=low` works), and ordinary comma-separated values
remain strings. To override a nested value, use an `extra_params.` dotted path such
as `extra_params.extra_body.chat_template_kwargs.enable_thinking=true`; these values
are parsed as booleans, nulls, numbers, or strings, with paired quotes preserving a
string. Environment extra parameters deep-merge with YAML `extra_params`.

Aliases, models, providers and protocols are separate concepts. Adding a
`translation` alias does not switch existing callers or insert a translation
prompt: select the alias explicitly and provide your own task messages.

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

`gemini_gateway` is only for `/v1/responses` gateways accepting Gemini-native
bodies, not standard OpenAI Responses endpoints. Use `provider: gemini` for
ordinary Gemini endpoints.




## Environment variable overrides

Prefer YAML `models` for model specifications. To configure or override an alias
temporarily through the environment, use `LLMACCESS_MODEL_<alias>`: the
`translation` alias uses `LLMACCESS_MODEL_translation`. Alias names are
case-sensitive; `LLMACCESS_MODEL` alone is not a default-model selection switch.
A complete specification looks like:

```bash
export LLMACCESS_MODEL_translation='provider=openai,protocol=chat,model=${TRANSLATION_MODEL},api_base=${API_BASE},api_key=${API_KEY}'
```

For an existing YAML alias, override just one field:

```bash
export LLMACCESS_MODEL_translation='temperature=0.7'
```

Other fields retain their YAML values. A brand-new alias still requires `model`.
Call-specific parameters take precedence over environment specifications.

Comma-separated specifications suit simple values. Use an `extra_params.` dotted path
for nested leaf values; use YAML `extra_params` for values containing commas. Missing
references in environment specifications remain unchanged; YAML references are strict.
