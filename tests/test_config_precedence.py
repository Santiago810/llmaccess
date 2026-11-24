import pytest
import yaml

from llmaccess import ModelConfigError, load_model_config
from llmaccess.config_store import default_config_text


def test_template_uses_direct_fields():
    models = yaml.safe_load(default_config_text())['models']
    for spec in models.values():
        assert 'model' in spec
        assert 'api_base' in spec
        assert not any(name.endswith('_env') for name in spec)


@pytest.mark.parametrize('source', ['process', 'dotenv'])
def test_environment_overrides_direct_yaml(tmp_path, monkeypatch, source):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / 'config.yaml'
    path.write_text('''
environment:
  API_BASE_oxygen: https://yaml-variable.example/v1
models:
  oxygen_inside:
    model: yaml-model
    api_base: https://yaml.example/v1
    api_key: yaml-key
''')
    variables = {
        'LLMACCESS_MODEL_oxygen_inside': 'model=environment-model,api_base=https://environment.example/v1,api_key=test-environment-key',
    }
    for name in variables:
        monkeypatch.delenv(name, raising=False)
    if source == 'process':
        for name, value in variables.items():
            monkeypatch.setenv(name, value)
    else:
        (tmp_path / '.env').write_text('\n'.join(f'{name}={value}' for name, value in variables.items()))
    config = load_model_config('oxygen_inside', config_path=path)
    assert config.model == 'environment-model'
    assert config.api_base == 'https://environment.example/v1'
    assert config.api_key == 'test-environment-key'
    overridden = load_model_config('oxygen_inside', config_path=path, overrides={'model': 'call-model'})
    assert overridden.model == 'call-model'


def test_partial_environment_spec_overlays_yaml(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('''
models:
  custom:
    model: yaml-model
    api_base: https://yaml.example/v1
    api_key: test-yaml-key
    temperature: 0.2
''')
    config = load_model_config('custom', env={
        'LLMACCESS_MODEL_custom': 'api_key=test-override-key,temperature=0.7',
    }, config_path=path)
    assert config.model == 'yaml-model'
    assert config.api_base == 'https://yaml.example/v1'
    assert config.api_key == 'test-override-key'
    assert config.temperature == 0.7


def test_environment_override_skips_missing_yaml_reference(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('models:\n  oxygen_inside:\n    api_key: ${MISSING_SECRET}\n')
    config = load_model_config('oxygen_inside', env={
        'LLMACCESS_MODEL_oxygen_inside': 'model=test-model,api_base=https://example.test/v1,api_key=test-key',
    }, config_path=path)
    assert config.api_key == 'test-key'


def test_process_overrides_dotenv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / 'config.yaml'
    path.write_text('models:\n  custom:\n    model: ${TEST_MODEL}\n')
    (tmp_path / '.env').write_text('TEST_MODEL=dotenv-model\n')
    monkeypatch.setenv('TEST_MODEL', 'process-model')
    assert load_model_config('custom', config_path=path).model == 'process-model'


def test_user_key_reference_remains_strict(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('models:\n  gpt5:\n    api_key: ${API_KEY}\n')
    with pytest.raises(ModelConfigError, match='API_KEY'):
        load_model_config('gpt5', env={}, config_path=path)


def test_partial_spec_skips_invalid_overridden_reference(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('models:\n  custom:\n    model: yaml-model\n    api_key: ${MISSING_KEY}\n')
    config = load_model_config('custom', env={
        'LLMACCESS_MODEL_custom': 'api_key=test-key',
    }, config_path=path)
    assert config.api_key == 'test-key'


@pytest.mark.parametrize('process_override', [False, True])
def test_dotenv_selects_config_path(tmp_path, monkeypatch, process_override):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('LLMACCESS_CONFIG', raising=False)
    dotenv_path = tmp_path / 'dotenv-config.yaml'
    dotenv_path.write_text('models:\n  custom:\n    model: dotenv-file-model\n')
    (tmp_path / '.env').write_text(f'LLMACCESS_CONFIG={dotenv_path}\n')
    expected = 'dotenv-file-model'
    if process_override:
        process_path = tmp_path / 'process-config.yaml'
        process_path.write_text('models:\n  custom:\n    model: process-file-model\n')
        monkeypatch.setenv('LLMACCESS_CONFIG', str(process_path))
        expected = 'process-file-model'
    assert load_model_config('custom').model == expected
