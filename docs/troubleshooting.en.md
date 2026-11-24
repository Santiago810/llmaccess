# Troubleshooting

[Back to README](../README.en.md) · [中文](troubleshooting.md)

| Problem | What to check |
|---|---|
| `llmaccess` command not found | Activate the virtual environment where the package is installed; alternatively run `python -m llmaccess --help`. |
| `init` reports an existing configuration | Edit the existing file. Initialization refuses to overwrite it and is not needed before each run. |
| Missing YAML variable reference | Supply `${VAR}` through YAML `environment` or an environment variable, or set the field directly. |
| YAML changes do not affect the endpoint or model | Check whether `LLMACCESS_CONFIG`, `LLMACCESS_MODEL_<alias>` or process variables override the file. |
| An alias is listed but requests fail | Listing does not validate connectivity or authentication. Check the model name, endpoint, key and protocol. |
| A key in project `.env` is not used | Run from the project directory, match the YAML variable name, and check for process overrides or an explicit isolated `env={}`. |
