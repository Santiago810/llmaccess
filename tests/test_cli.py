"""Installed command-line onboarding contracts."""

import os
import stat
import subprocess
import sys

import pytest
import yaml


def run_cli(*arguments, cwd=None):
    environment = dict(os.environ)
    environment['PYTHONPATH'] = os.path.abspath('src')
    return subprocess.run(
        [sys.executable, '-m', 'llmaccess', *arguments],
        capture_output=True, text=True, env=environment, cwd=cwd,
    )


def test_init_creates_direct_field_template(tmp_path):
    result = run_cli('init')
    assert result.returncode == 0, result.stderr
    path = tmp_path / '.llmaccess' / 'config.yaml'
    data = yaml.safe_load(path.read_text())
    assert 'model' in data['models']['gpt']
    assert 'api_base' in data['models']['gpt']
    assert data['models']['gemini']['provider'] == 'gemini_gateway'
    assert data['models']['chat']['api_key'] == '${LLM_API_KEY}'
    if os.name == 'posix':
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_init_refuses_to_overwrite(tmp_path):
    path = tmp_path / 'custom.yaml'
    path.write_text('original-content')
    result = run_cli('init', '--config', str(path))
    assert result.returncode != 0
    assert path.read_text() == 'original-content'


def test_init_respects_uppercase_existing_file(tmp_path):
    directory = tmp_path / '.llmaccess'
    directory.mkdir()
    path = directory / 'config.YAML'
    path.write_text('{}')
    result = run_cli('init')
    assert result.returncode != 0
    assert 'config.yaml' not in {entry.name for entry in directory.iterdir()}


def test_init_uses_environment_path(monkeypatch, tmp_path):
    path = tmp_path / 'selected.yaml'
    monkeypatch.setenv('LLMACCESS_CONFIG', str(path))
    result = run_cli('init')
    assert result.returncode == 0
    assert path.is_file()


def test_aliases_does_not_print_credentials(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('models:\n  demo:\n    model: test\n    api_key: example-secret\n')
    result = run_cli('aliases', '--config', str(path))
    assert result.returncode == 0, result.stderr
    assert 'demo' in result.stdout.splitlines()
    assert 'example-secret' not in result.stdout + result.stderr


def test_malformed_yaml_is_clean_error(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('models: [invalid')
    result = run_cli('aliases', '--config', str(path))
    assert result.returncode != 0
    assert 'Traceback' not in result.stderr


def test_import_does_not_load_dotenv_or_change_logging(tmp_path):
    (tmp_path / '.env').write_text('LLMACCESS_IMPORT_TEST=private-value\n')
    code = '''
import logging
import os
logging.getLogger('httpx').setLevel(logging.DEBUG)
logging.getLogger('LiteLLM').setLevel(logging.ERROR)
import llmaccess
assert 'LLMACCESS_IMPORT_TEST' not in os.environ
assert logging.getLogger('httpx').level == logging.DEBUG
assert logging.getLogger('LiteLLM').level == logging.ERROR
assert 'litellm' not in __import__('sys').modules
'''
    environment = dict(os.environ, PYTHONPATH=os.path.abspath('src'))
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('arguments', [(), ('--help',), ('--version',)])
def test_help_and_version(arguments):
    result = run_cli(*arguments)
    assert result.returncode == 0, result.stderr


def test_model_list_merges_yaml_dotenv_and_process_environment(tmp_path, monkeypatch):
    path = tmp_path / 'config.yaml'
    path.write_text('''
environment:
  MODEL_LIST_NAME: yaml-model
  MODEL_LIST_BASE: https://yaml.example/v1
models:
  demo:
    model: ${MODEL_LIST_NAME}
    api_base: ${MODEL_LIST_BASE}
    api_key: ${MODEL_LIST_KEY}
    temperature: 0.2
    max_tokens: 100
    extra_params:
      reasoning:
        effort: ${MODEL_LIST_EFFORT}
''')
    (tmp_path / '.env').write_text(f'''
LLMACCESS_CONFIG={path}
MODEL_LIST_NAME=dotenv-model
MODEL_LIST_BASE=https://dotenv.example/v1
MODEL_LIST_KEY=dotenv-secret
MODEL_LIST_EFFORT=low
LLMACCESS_MODEL_demo=temperature=0.7,top_p=0.9
LLMACCESS_MODEL_env_only=model=environment-model,api_base=localhost:8080,reasoning_effort=high
''')
    monkeypatch.setenv('MODEL_LIST_NAME', 'process-model')
    monkeypatch.setenv('MODEL_LIST_KEY', 'process-secret')
    result = run_cli('model', 'list', cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    models = yaml.safe_load(result.stdout)['models']
    assert list(models) == sorted(models)
    demo = models['demo']
    assert demo['model'] == 'process-model'
    assert demo['api_base'] == 'https://dotenv.example/v1'
    assert 'api_key' not in demo
    assert demo['temperature'] == 0.7
    assert demo['top_p'] == 0.9
    assert demo['max_tokens'] == 100
    assert demo['provider'] == 'openai'
    assert demo['protocol'] == 'chat'
    assert demo['timeout'] == 300.0
    assert demo['num_retries'] == 2
    assert demo['extra_params'] == {'reasoning': {'effort': 'low'}}
    assert models['env_only']['model'] == 'environment-model'
    assert models['env_only']['api_base'] == 'http://localhost:8080/v1'
    assert models['env_only']['extra_params'] == {'reasoning_effort': 'high'}
    assert 'process-secret' not in result.stdout + result.stderr
    assert 'dotenv-secret' not in result.stdout + result.stderr


@pytest.mark.parametrize('show_secrets', [False, True])
def test_model_list_credentials_and_nested_parameters(tmp_path, monkeypatch, show_secrets):
    path = tmp_path / 'config.yaml'
    path.write_text('''
models:
  demo:
    model: 模型示例
    api_key: ${MODEL_LIST_KEY}
    extra_params:
      headers:
        Authorization: bearer-secret
        X-API-Key: header-secret
      credentials:
        - access_token: nested-secret
          api_key: nested-api-secret
      max_tokens: 123
      enable_thinking: false
''')
    monkeypatch.setenv('MODEL_LIST_KEY', 'process-secret')
    flags = ('--show-secrets',) if show_secrets else ()
    result = run_cli('model', 'list', '--config', str(path), *flags, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    demo = yaml.safe_load(result.stdout)['models']['demo']
    assert demo['model'] == '模型示例'
    assert 'api_key' not in demo
    assert 'process-secret' not in result.stdout + result.stderr
    assert 'header-secret' not in result.stdout + result.stderr
    assert 'nested-api-secret' not in result.stdout + result.stderr
    extra = demo['extra_params']
    assert extra['headers']['Authorization'] == ('bearer-secret' if show_secrets else '***')
    assert 'X-API-Key' not in extra['headers']
    assert 'api_key' not in extra['credentials'][0]
    assert extra['credentials'][0]['access_token'] == ('nested-secret' if show_secrets else '***')
    assert extra['max_tokens'] == 123
    assert extra['enable_thinking'] is False


def test_model_list_reloads_file_and_environment(tmp_path, monkeypatch, capsys):
    from llmaccess.cli import main

    monkeypatch.chdir(tmp_path)
    path = tmp_path / 'config.yaml'
    path.write_text('models:\n  demo:\n    model: first-model\n')
    arguments = ['model', 'list', '--config', str(path)]
    assert main(arguments) == 0
    assert yaml.safe_load(capsys.readouterr().out)['models']['demo']['model'] == 'first-model'
    path.write_text('models:\n  demo:\n    model: second-model\n    temperature: 0.1\n')
    monkeypatch.setenv('LLMACCESS_MODEL_demo', 'temperature=0.8')
    assert main(arguments) == 0
    demo = yaml.safe_load(capsys.readouterr().out)['models']['demo']
    assert demo['model'] == 'second-model'
    assert demo['temperature'] == 0.8


@pytest.mark.parametrize('show_secrets', [False, True])
def test_model_list_ignores_missing_api_key(tmp_path, monkeypatch, show_secrets):
    from llmaccess import ModelConfigError, load_model_config

    monkeypatch.delenv('API_KEY', raising=False)
    path = tmp_path / 'config.yaml'
    path.write_text('''
models:
  demo:
    model: demo-model
    api_base: https://example.test/v1
    api_key: ${API_KEY}
    temperature: 0.2
''')
    flags = ('--show-secrets',) if show_secrets else ()
    result = run_cli('model', 'list', '--config', str(path), *flags, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    demo = yaml.safe_load(result.stdout)['models']['demo']
    assert demo['model'] == 'demo-model'
    assert demo['temperature'] == 0.2
    assert 'api_key' not in demo
    assert 'API_KEY' not in result.stdout
    with pytest.raises(ModelConfigError, match='API_KEY'):
        load_model_config('demo', config_path=path, env={})


def test_model_list_does_not_resolve_environment_api_key(tmp_path, monkeypatch):
    path = tmp_path / 'config.yaml'
    path.write_text('{}')
    monkeypatch.setenv('MODEL_LIST_CYCLIC_KEY', '${MODEL_LIST_CYCLIC_KEY}')
    monkeypatch.setenv('LLMACCESS_MODEL_demo', 'model=demo-model,api_key=${MODEL_LIST_CYCLIC_KEY}')
    result = run_cli('model', 'list', '--config', str(path), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    demo = yaml.safe_load(result.stdout)['models']['demo']
    assert demo['model'] == 'demo-model'
    assert 'api_key' not in demo


def test_model_list_continues_after_invalid_model(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('''
models:
  broken:
    model: ${MODEL_LIST_MISSING_VARIABLE}
  valid:
    model: valid-model
''')
    result = run_cli('model', 'list', '--config', str(path), cwd=tmp_path)
    assert result.returncode == 1
    models = yaml.safe_load(result.stdout)['models']
    assert 'MODEL_LIST_MISSING_VARIABLE' in models['broken']['error']
    assert models['valid']['model'] == 'valid-model'
    assert "model alias 'broken'" in result.stderr
    assert 'Traceback' not in result.stderr


@pytest.mark.parametrize('contents', ['models: [invalid', None])
def test_model_list_configuration_errors(tmp_path, contents):
    path = tmp_path / 'config.yaml'
    if contents is not None:
        path.write_text(contents)
    result = run_cli('model', 'list', '--config', str(path), cwd=tmp_path)
    assert result.returncode == 1
    assert 'Configuration error:' in result.stderr
    assert 'Traceback' not in result.stderr
    assert not result.stdout


def test_model_list_empty_configuration(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('{}')
    result = run_cli('model', 'list', '--config', str(path), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert yaml.safe_load(result.stdout) == {'models': {}}


def test_model_list_without_yaml(tmp_path, monkeypatch):
    monkeypatch.setenv('LLMACCESS_MODEL_env_only', 'model=environment-model')
    result = run_cli('model', 'list', cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    model = yaml.safe_load(result.stdout)['models']['env_only']
    assert model['model'] == 'environment-model'
    assert model['api_base'] is None
    assert 'api_key' not in model


@pytest.mark.parametrize('arguments', [('model', '--help'), ('model', 'list', '--help')])
def test_model_help(arguments):
    result = run_cli(*arguments)
    assert result.returncode == 0, result.stderr
