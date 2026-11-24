# Self-hosted models and endpoint overrides

[Back to README](../README.en.md) · [中文](self-hosted.md)

## `api_base` auto-completion

`api_base` may be given as a bare IP and port; missing parts are filled in for
every alias, in YAML, environment variables, and call overrides:

| `api_base` input | Resolved URL |
| --- | --- |
| `127.0.0.1` | `http://127.0.0.1:8000/v1` (default port 8000, default path `/v1`) |
| `127.0.0.1:9000` | `http://127.0.0.1:9000/v1` |
| `127.0.0.1:9000/infer` | `http://127.0.0.1:9000/infer` (explicit path kept) |
| `[::1]:9000` | `http://[::1]:9000/v1` (IPv6 needs brackets; quote it in YAML) |
| `http://127.0.0.1:8000/v1` | Unchanged |
| `https://example.test/v1` | Unchanged |

Values already carrying `http://` / `https://` are kept verbatim and never receive
an additional port or `/v1` path.

## Pointing an existing alias at a local deployment

When the same model is deployed locally or on a test machine (for example the
GLM-5.3 behind the `glm` alias), there is no need to edit the configuration file
or add an alias: use `LLMACCESS_MODEL_<alias>` to override `api_base` alone and
keep reusing the request parameters from YAML.

```bash
export LLMACCESS_MODEL_glm='api_base=10.11.11.11'
```

Given this configuration:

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

| `LLMACCESS_MODEL_glm` | Resolved `api_base` |
| --- | --- |
| Unset | `https://gateway.example/v1` (YAML value) |
| `api_base=10.11.11.11` | `http://10.11.11.11:8000/v1` |
| `api_base=10.11.11.11:9000` | `http://10.11.11.11:9000/v1` |
| `api_base=http://10.11.11.11:8080/v1` | Unchanged |

In all four cases `model`, `api_key`, `temperature` and
`extra_params.reasoning_effort` keep their YAML values, and port and path are
filled in per the table above. Remove the override with `unset LLMACCESS_MODEL_glm`.

Separate additional fields with commas, such as `api_base=10.11.11.11,temperature=0`.
Note that `extra_params` is replaced as a whole: as soon as the specification
contains a key belonging to `extra_params`, such as `reasoning_effort=high`, the
YAML `extra_params` is discarded entirely, so any keys worth keeping must be
restated in the specification. Overriding `api_base` alone is unaffected.

## Unauthenticated vLLM / self-hosted models

`provider: vllm` (or `hosted_vllm`) does not require a real key by default. Configure `~/.llmaccess/config.yaml` directly:

```yaml
models:
  local_vllm:
    provider: vllm
    model: your-served-model
    api_base: 127.0.0.1:8000     # same as http://127.0.0.1:8000/v1
```

```python
from llmaccess import ModelFactory

model = ModelFactory.create("local_vllm")
response = model.generate([{"role": "user", "content": "Hello"}])
print(response.text)
```

Replace the alias, model and URL with your server's values. No `api_key` field or key environment variable is needed;
remove `api_key: ${API_KEY}` from an existing configuration. Without a configured key, the client passes
the SDK placeholder `unused`; this does not guarantee that no Authorization header is sent.
Servers with authentication enabled can still use an explicit `api_key`.
For temporary authentication, set `LLMACCESS_MODEL_<alias>=api_key=your-key`.
