# llmaccess

[中文](README.md) | English

A unified Python model client built on LiteLLM. Call different services through model aliases with consistent messages and responses. Supports sync, async, streaming, reasoning and embeddings.

## Quick start

### 1. Install

Requires Python 3.10+. Download or clone this repository, then run from its directory:

```bash
python -m pip install .
llmaccess init
```

### 2. Shared settings in YAML, private keys in project .env

Edit the generated `~/.llmaccess/config.yaml`, replacing the model name and endpoint with your service's actual values:

```yaml
models:
  chat:
    model: your-chat-model
    api_base: https://gateway.example/v1
    api_key: ${LLM_API_KEY}
```

Multiple projects can reuse this YAML. Create `.env` at the **root of the project using llmaccess** and fill in your key:

```dotenv
LLM_API_KEY=your-api-key
```

Add `.env` to your project's `.gitignore`; see [.env.example](.env.example). Each project supplies its own key while shared YAML keeps the `${LLM_API_KEY}` reference. Omit `api_key` for an unauthenticated self-hosted endpoint.

### 3. Make your first request

Save this as `example.py` in your project:

```python
from llmaccess import ModelFactory

model = ModelFactory.create("chat")
response = model.generate([{"role": "user", "content": "Hello!"}])
print(response.text)
```

Run from the project root:

```bash
python example.py
```

`.env` is read automatically; no `export` or `load_dotenv()` call is needed. The search starts at the working directory and walks up to the nearest `.env`. Process variables override matching values.

To use another model, add an alias to YAML and select it with `ModelFactory.create("your-alias")`. Run `llmaccess aliases` to list configured aliases, or `llmaccess model list` to show current model settings after merging YAML, project `.env`, and process variables. API key fields are omitted; other credentials are redacted by default.

## Tutorials

- [Configuration](docs/configuration.en.md): two-file setup, multiple models and keys, paths, precedence and protocols.
- [Async and streaming](docs/streaming.en.md): unified responses, call parameters, sync streams and async requests.
- [Reasoning, embeddings and errors](docs/advanced.en.md): reasoning settings, embedding models and error handling.
- [Self-hosted models and endpoint overrides](docs/self-hosted.en.md): vLLM, URL completion and environment overrides.
- [Troubleshooting](docs/troubleshooting.en.md): command, configuration and request issues.
- [Development and publishing](docs/development.en.md): project structure, extensions and tests.
