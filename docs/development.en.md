# Development and publishing

[Back to README](../README.en.md) · [中文](development.md)

## Local installation

Use a virtual environment. From the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
llmaccess --version
```

On Windows, activate with `.venv\Scripts\activate`. Both the import and command names are `llmaccess`; you can also run commands with `python -m llmaccess`.

## Project structure and extensions

```text
src/llmaccess/
  config.py / config_store.py    Configuration parsing and file loading
  config_template.yaml          Configuration examples copied during initialization
  adapter/                      LiteLLM calls and unified interface
  normalizer/                   Response detection and normalization
  providers/gemini_gateway.py    Custom gateway protocol
  cli.py                        Configuration initialization and alias listing
tests/                          Offline and opt-in integration tests
```

Start with YAML for new models. For unusual endpoints, use `GeminiGatewayLLM` as
a reference for implementing LiteLLM `CustomLLM`. Extend response parsing by
subclassing `ResponseNormalizer` and registering with
`register_normalizer(instance, provider="my-provider")`. Actual response structure
takes priority over the protocol fallback; explicitly registered provider normalizers
take precedence.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m build
```

Default tests do not contact real models. Integration tests make live requests
and can incur charges; configure the aliases used by those tests first:

```bash
LLMACCESS_RUN_INTEGRATION=1 python -m pytest tests/test_integration.py -v
```

## License and publishing

The project adopts MIT and its package metadata declares `MIT`; the full license
text still needs to be added to the root `LICENSE` file. No PyPI upload has been
performed. Before releasing, verify rights to the code and sanitized fixtures,
add the license file, confirm PyPI name availability and inspect `dist/`. `python -m build`
produces wheel and source distributions; maintainers should perform uploads separately.
Bundled endpoints include real environment presets; inspect internal addresses
and model names and replace them with public examples before a public release.
