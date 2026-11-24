"""YAML configuration and isolation contracts."""

import pytest

from llmaccess import ModelConfig, ModelConfigError, ModelFactory, list_aliases, load_model_config


@pytest.fixture
def config_file(tmp_path):
    def write(content):
        path = tmp_path / 'config.yaml'
        path.write_text(content, encoding='utf-8')
        return path

    return write


def test_yaml_environment_supplies_referenced_values(config_file):
    path = config_file('''
environment:
  OPENAI5_MODEL: configured-model
  API_BASE: https://gateway.example/v1
  API_KEY: example-secret
models:
  gpt5:
    protocol: responses
    model: ${OPENAI5_MODEL}
    api_base: ${API_BASE}
    api_key: ${API_KEY}
''')
    config = load_model_config('gpt5', env={}, config_path=path)
    assert config.model == 'configured-model'
    assert config.protocol == 'responses'
    assert config.api_key == 'example-secret'


def test_yaml_model_uses_explicit_protocol(config_file):
    path = config_file('''
models:
  gpt5:
    protocol: responses
    model: replacement
    api_base: https://gateway.example/v1
    temperature: 0.5
    extra_params:
      reasoning:
        effort: high
''')
    config = load_model_config('gpt5', env={}, config_path=path)
    assert config.model == 'replacement'
    assert config.protocol == 'responses'
    assert config.temperature == 0.5
    assert config.extra_params == {'reasoning': {'effort': 'high'}}


def test_yaml_interpolation_preserves_nested_types(config_file):
    path = config_file('''
environment:
  MODEL_NAME: test-model
  TEMP: 0.25
models:
  custom:
    model: ${MODEL_NAME}
    api_key: ${TOKEN}
    temperature: ${TEMP}
    extra_params:
      metadata:
        labels: [test, '${MODEL_NAME}']
''')
    config = load_model_config('custom', env={'TOKEN': 'example-secret'}, config_path=path)
    assert config.model == 'test-model'
    assert config.temperature == 0.25
    assert config.extra_params['metadata']['labels'] == ['test', 'test-model']


def test_process_environment_overrides_yaml_environment(config_file):
    path = config_file('environment:\n  QWEN_MODEL_3_5: yaml-model\nmodels:\n  custom:\n    model: ${QWEN_MODEL_3_5}\n')
    config = load_model_config('custom', env={'QWEN_MODEL_3_5': 'env-model'}, config_path=path)
    assert config.model == 'env-model'


def test_alias_listing_includes_yaml(config_file):
    path = config_file('models:\n  custom:\n    model: yaml-model\n')
    aliases = list_aliases(env={'LLMACCESS_MODEL_other': 'model=other'}, config_path=path)
    assert aliases == ['custom', 'other']
    assert ModelFactory.available(env={}, config_path=path) == list_aliases(env={}, config_path=path)


@pytest.mark.parametrize('filename', ['config.yaml', 'config.YAML'])
def test_home_configuration_filename(monkeypatch, tmp_path, filename):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.delenv('LLMACCESS_CONFIG', raising=False)
    directory = tmp_path / '.llmaccess'
    directory.mkdir()
    (directory / filename).write_text('models:\n  custom:\n    model: home-model\n')
    assert load_model_config('custom', env={}).model == 'home-model'


def test_lowercase_filename_has_priority(monkeypatch, tmp_path):
    monkeypatch.setenv('HOME', str(tmp_path))
    directory = tmp_path / '.llmaccess'
    directory.mkdir()
    (directory / 'config.YAML').write_text('models:\n  custom:\n    model: uppercase\n')
    (directory / 'config.yaml').write_text('models:\n  custom:\n    model: lowercase\n')
    assert load_model_config('custom', env={}).model == 'lowercase'


def test_environment_selects_path(config_file):
    path = config_file('models:\n  custom:\n    model: selected\n')
    assert load_model_config('custom', env={'LLMACCESS_CONFIG': str(path)}).model == 'selected'


def test_explicit_missing_file_is_error(tmp_path):
    with pytest.raises(ModelConfigError, match='config'):
        load_model_config('gpt5', env={}, config_path=tmp_path / 'missing.yaml')


@pytest.mark.parametrize('content', [
    '[a, b]',
    'models: [bad]',
    'environment: [bad]',
    'models:\n  custom: bad',
    'models:\n  custom:\n    model: [bad]',
    'models:\n  custom:\n    model: m\n    temperature: not-a-number',
    'models:\n  custom:\n    model: m\n    extra_params: [bad]',
    'models:\n  custom:\n    model: m\n    unsupported: bad',
    'provider_aliases: [bad]',
    'models: !!python/object:example.Bad {}',
])
def test_invalid_yaml_is_config_error(config_file, content):
    with pytest.raises(ModelConfigError):
        load_model_config('custom', env={}, config_path=config_file(content))


def test_missing_yaml_variable_is_error(config_file):
    path = config_file('models:\n  custom:\n    model: ${MISSING_MODEL}\n')
    with pytest.raises(ModelConfigError, match='MISSING_MODEL'):
        load_model_config('custom', env={}, config_path=path)


def test_yaml_parser_error_does_not_expose_secrets(config_file):
    path = config_file('environment:\n  API_KEY: [example-secret\n')
    with pytest.raises(ModelConfigError) as captured:
        load_model_config('custom', env={}, config_path=path)
    assert 'example-secret' not in str(captured.value)


def test_explicit_env_does_not_read_dotenv(monkeypatch, tmp_path, config_file):
    monkeypatch.chdir(tmp_path)
    (tmp_path / '.env').write_text('QWEN_MODEL_3_5=dotenv-model\nAPI_BASE=https://example.test/v1\n')
    config = load_model_config('chat', env={}, config_path=config_file('models:\n  chat:\n    model: explicit-model\n    api_base: https://yaml.example/v1\n'))
    assert config.model == 'explicit-model'
    assert config.api_base != 'https://example.test/v1'
    assert config.api_key is None


def test_lazy_dotenv_is_read_without_mutating_environment(monkeypatch, tmp_path, config_file):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('QWEN_MODEL_3_5', raising=False)
    monkeypatch.delenv('API_BASE', raising=False)
    (tmp_path / '.env').write_text('QWEN_MODEL_3_5=dotenv-model\nAPI_BASE=https://example.test/v1\n')
    config = load_model_config('custom', config_path=config_file('models:\n  custom:\n    model: ${QWEN_MODEL_3_5}\n    api_base: ${API_BASE}\n'))
    assert config.model == 'dotenv-model'
    import os
    assert 'QWEN_MODEL_3_5' not in os.environ


def test_factory_cache_tracks_configuration(config_file):
    ModelFactory.clear_cache()
    path = config_file('models:\n  custom:\n    model: first\n    api_base: https://example.test/v1\n    api_key: first-secret\n')
    first = ModelFactory.create('custom', env={}, config_path=path)
    assert first is ModelFactory.create('custom', env={}, config_path=path)
    config_file('models:\n  custom:\n    model: second\n    api_base: https://example.test/v1\n    api_key: second-secret\n')
    second = ModelFactory.create('custom', env={}, config_path=path)
    assert first is not second
    assert second.model == 'second'
    assert second.config.api_key == 'second-secret'
    ModelFactory.clear_cache()


def test_factory_cache_isolates_explicit_environment():
    ModelFactory.clear_cache()
    base = 'api_base=https://example.test/v1'
    first = ModelFactory.create('x', env={'LLMACCESS_MODEL_x': f'model=first,{base}'})
    second = ModelFactory.create('x', env={'LLMACCESS_MODEL_x': f'model=second,{base}'})
    assert first is not second
    assert second.model == 'second'
    ModelFactory.clear_cache()


def test_model_config_repr_hides_api_key():
    assert 'example-secret' not in repr(ModelConfig(alias='x', model='m', api_key='example-secret'))


@pytest.mark.parametrize('raw,expected', [
    ('1234', '1234'),
    ('1e3', '1e3'),
])
def test_numeric_api_key_in_yaml_is_coerced_to_string(config_file, raw, expected):
    """YAML 里不加引号的纯数字密钥会被解析成 int，补引号不该是用户的责任。"""
    path = config_file(
        f'models:\n  custom:\n    model: m\n    api_base: 127.0.0.1:8000\n    api_key: {raw}\n'
    )
    config = load_model_config('custom', env={}, config_path=path)
    assert config.api_key == expected


def test_leading_zero_api_key_needs_quotes(config_file):
    """YAML 先把 0755 按八进制解析成 493，密钥的原文到不了我们手里。

    转成字符串只能得到 '493'。这类密钥必须加引号，模板注释里写明了这一点。
    """
    path = config_file(
        'models:\n  custom:\n    model: m\n    api_base: 127.0.0.1:8000\n    api_key: 0755\n'
    )
    assert load_model_config('custom', env={}, config_path=path).api_key == '493'


def test_numeric_api_base_in_yaml_is_coerced_to_string(config_file):
    path = config_file('models:\n  custom:\n    model: m\n    api_base: 8000\n')
    assert load_model_config('custom', env={}, config_path=path).api_base == 'http://8000:8000/v1'


@pytest.mark.parametrize('name', ['api_key', 'api_base'])
@pytest.mark.parametrize('raw', ['true', '{nested: value}', '[one, two]'])
def test_non_scalar_connection_field_is_still_rejected(config_file, name, raw):
    """只放过数字；bool 和容器仍旧报错，否则 true 会静悄悄变成密钥 'True'。"""
    path = config_file(f'models:\n  custom:\n    model: m\n    {name}: {raw}\n')
    with pytest.raises(ModelConfigError, match=name):
        load_model_config('custom', env={}, config_path=path)


def test_connection_params_does_not_mutate_configured_key():
    """占位值只进本次调用的参数，不回写 config——否则无密钥与占位值再难区分。"""
    config = ModelConfig(alias='x', model='m', api_base='https://example.test/v1')
    assert config.connection_params()['api_key'] == 'unused'
    assert config.api_key is None


def test_nested_environment_references_are_resolved(config_file):
    path = config_file('environment:\n  MODEL_NAME: ${ACTUAL_MODEL}\nmodels:\n  custom:\n    model: ${MODEL_NAME}\n')
    assert load_model_config('custom', env={'ACTUAL_MODEL': 'resolved'}, config_path=path).model == 'resolved'


def test_dotenv_nested_references_are_resolved(monkeypatch, tmp_path, config_file):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('QWEN_MODEL_3_5', raising=False)
    monkeypatch.delenv('API_BASE', raising=False)
    (tmp_path / '.env').write_text('HOST=gateway.example\nAPI_BASE=https://${HOST}/v1\nQWEN_MODEL_3_5=m\n')
    config = load_model_config('custom', config_path=config_file('models:\n  custom:\n    model: ${QWEN_MODEL_3_5}\n    api_base: ${API_BASE}\n'))
    assert config.api_base == 'https://gateway.example/v1'


def test_cyclic_environment_reference_is_config_error(config_file):
    path = config_file('environment:\n  MODEL_NAME: ${MODEL_NAME}\nmodels:\n  custom:\n    model: ${MODEL_NAME}\n')
    with pytest.raises(ModelConfigError, match='cyclic'):
        load_model_config('custom', env={}, config_path=path)


def test_recursive_yaml_anchor_is_config_error(config_file):
    path = config_file('models:\n  custom:\n    model: m\n    extra_params: &params\n      nested: *params\n')
    with pytest.raises(ModelConfigError, match='cyclic'):
        load_model_config('custom', env={}, config_path=path)


def test_factory_overrides_replace_unresolved_yaml_fields(config_file):
    path = config_file('models:\n  custom:\n    model: ${MISSING}\n    api_base: https://example.test/v1\n')
    assert ModelFactory.create('custom', env={}, config_path=path, model='replacement').model == 'replacement'


def test_nested_mapping_keys_are_validated(config_file):
    path = config_file('models:\n  custom:\n    model: m\n    extra_params:\n      metadata: {1: one, label: two}\n')
    with pytest.raises(ModelConfigError, match='key'):
        ModelFactory.create('custom', env={}, config_path=path)


def test_invalid_protocol_does_not_expose_interpolated_secret(config_file):
    path = config_file('models:\n  custom:\n    model: m\n    protocol: ${TOKEN}\n')
    with pytest.raises(ModelConfigError) as captured:
        load_model_config('custom', env={'TOKEN': 'dummy-secret'}, config_path=path)
    assert 'dummy-secret' not in str(captured.value)


def test_per_call_params_do_not_mutate_cached_configuration(config_file):
    from llmaccess.params import build_call_params
    from llmaccess.request import ModelRequest
    path = config_file('models:\n  custom:\n    model: m\n    api_base: https://example.test/v1\n    api_key: dummy\n    protocol: gemini_native\n    extra_params:\n      generation_config: {temperature: 0.5}\n')
    config = ModelFactory.create('custom', env={}, config_path=path).config
    first = build_call_params(
        ModelRequest(messages=[], extra_params={
            'generation_config': {'thinkingConfig': {'includeThoughts': True}},
        }),
        config,
    )
    second = build_call_params(ModelRequest(messages=[]), config)
    assert first['generation_config']['thinkingConfig']['includeThoughts'] is True
    assert 'thinkingConfig' not in second['generation_config']
    assert config.extra_params == {'generation_config': {'temperature': 0.5}}


def test_explicit_environment_cannot_fall_back_to_process_connection(monkeypatch, config_file):
    """缺 api_base 时在创建期就拒绝，litellm 没机会去读进程里的真密钥。"""
    monkeypatch.setenv('OPENAI_API_KEY', 'unrelated-secret')
    monkeypatch.setenv('OPENAI_BASE_URL', 'https://unrelated.example/v1')
    path = config_file('models:\n  custom:\n    model: m\n')
    with pytest.raises(ModelConfigError, match='api_base'):
        ModelFactory.create('custom', env={}, config_path=path, cache=False)


def test_custom_endpoint_without_key_uses_placeholder(config_file):
    """自建 api_base 未配密钥时补占位值，不再要求用户为无鉴权服务编造一个。"""
    from llmaccess.params import build_call_params
    from llmaccess.request import ModelRequest
    path = config_file('models:\n  custom:\n    model: m\n    api_base: http://192.0.2.1:8000/v1\n')
    config = ModelFactory.create('custom', env={}, config_path=path, cache=False).config
    assert build_call_params(ModelRequest(messages=[]), config)['api_key'] == 'unused'


def test_alias_without_api_base_is_rejected_at_creation(config_file):
    """缺 api_base 时直接报错，不透传给 litellm 去读 OPENAI_BASE_URL。"""
    path = config_file('models:\n  custom:\n    model: m\n')
    with pytest.raises(ModelConfigError, match='api_base'):
        ModelFactory.create('custom', env={}, config_path=path, cache=False)


def test_explicit_vllm_without_auth_uses_no_process_key(monkeypatch, config_file):
    from llmaccess.params import build_call_params
    from llmaccess.request import ModelRequest
    monkeypatch.setenv('OPENAI_API_KEY', 'unrelated-secret')
    path = config_file('models:\n  custom:\n    model: m\n    provider: vllm\n    api_base: https://example.test/v1\n')
    config = ModelFactory.create('custom', env={}, config_path=path).config
    assert build_call_params(ModelRequest(messages=[]), config)['api_key'] == 'unused'


@pytest.mark.parametrize('provider', ['vllm', 'hosted_vllm'])
def test_vllm_without_auth_uses_placeholder_in_default_environment(monkeypatch, config_file, provider):
    monkeypatch.setenv('OPENAI_API_KEY', 'unrelated-secret')
    path = config_file(f'models:\n  custom:\n    model: m\n    provider: {provider}\n    api_base: http://localhost:8000/v1\n')
    config = load_model_config('custom', config_path=path)
    assert config.connection_params()['api_key'] == 'unused'


def test_vllm_alias_does_not_require_key(config_file):
    path = config_file(
        'models:\n  local_vllm:\n    model: m\n    provider: vllm\n    api_base: 127.0.0.1\n'
    )
    config = load_model_config('local_vllm', env={}, config_path=path)
    assert config.api_key is None
    assert config.connection_params()['api_key'] == 'unused'


@pytest.mark.parametrize('source', ['yaml', 'environment'])
def test_vllm_optional_authentication_is_preserved(config_file, source):
    text = 'models:\n  local_vllm:\n    model: m\n    api_base: http://localhost:8000/v1\n'
    if source == 'yaml':
        text += '    api_key: configured-secret\n'
    environment = (
        {'LLMACCESS_MODEL_local_vllm': 'api_key=configured-secret'}
        if source == 'environment' else {}
    )
    config = load_model_config('local_vllm', env=environment, config_path=config_file(text))
    assert config.connection_params()['api_key'] == 'configured-secret'


@pytest.mark.parametrize('source', ['yaml', 'environment_reference', 'environment_spec', 'override'])
@pytest.mark.parametrize('address,expected', [
    ('127.0.0.1', 'http://127.0.0.1:8000/v1'),
    ('127.0.0.1:9000', 'http://127.0.0.1:9000/v1'),
    ('http://127.0.0.1:8000/v1', 'http://127.0.0.1:8000/v1'),
    ('https://example.test/v1', 'https://example.test/v1'),
    # 省略协议时保留显式路径，不把默认端口插到路径后面
    ('127.0.0.1:9000/infer', 'http://127.0.0.1:9000/infer'),
    ('example.test/v1', 'http://example.test:8000/v1'),
    # IPv6 字面量里的冒号不是端口分隔符
    ('[::1]:9000', 'http://[::1]:9000/v1'),
    ('[::1]', 'http://[::1]:8000/v1'),
])
def test_api_base_address_formats_from_all_sources(config_file, source, address, expected):
    """api_base 的 IP 归一化对任意别名生效，不再绑定已移除的 ip_model。"""
    text = 'models:\n  any_alias:\n    model: m\n    api_base: http://localhost:8000/v1\n'
    environment = {}
    overrides = {}
    if source == 'yaml':
        # 引号必需：裸 [::1] 在 YAML 里会被解析成 flow sequence
        text = f'models:\n  any_alias:\n    model: m\n    api_base: "{address}"\n'
    elif source == 'environment_reference':
        text = 'models:\n  any_alias:\n    model: m\n    api_base: ${MODEL_ADDRESS}\n'
        environment['MODEL_ADDRESS'] = address
    elif source == 'environment_spec':
        environment['LLMACCESS_MODEL_any_alias'] = f'api_base={address}'
    else:
        overrides['api_base'] = address
    config = load_model_config(
        'any_alias', env=environment, config_path=config_file(text), overrides=overrides
    )
    assert config.api_base == expected


@pytest.mark.parametrize('field', ['api_key', 'api_base'])
@pytest.mark.parametrize('value', [None, '', '   '])
@pytest.mark.parametrize('source', ['configuration', 'request'])
def test_final_generation_connection_cannot_enable_environment_fallback(config_file, field, value, source):
    from llmaccess.params import build_call_params
    from llmaccess.request import ModelRequest
    path = config_file('models:\n  custom:\n    model: m\n    api_base: https://example.test/v1\n    api_key: dummy\n')
    config = ModelFactory.create('custom', env={}, config_path=path, cache=False).config
    request = ModelRequest(messages=[])
    if source == 'configuration':
        config.extra_params[field] = value
    else:
        request.extra_params[field] = value
    with pytest.raises(ModelConfigError, match=field):
        build_call_params(request, config)


@pytest.mark.parametrize('method', ['embed', 'compute_ppl'])
@pytest.mark.parametrize('field', ['api_key', 'api_base'])
def test_final_auxiliary_connection_cannot_enable_environment_fallback(config_file, method, field):
    from unittest.mock import Mock
    path = config_file('models:\n  custom:\n    model: m\n    api_base: https://example.test/v1\n    api_key: dummy\n')
    model = ModelFactory.create('custom', env={}, config_path=path)
    with pytest.raises(ModelConfigError, match=field):
        if method == 'embed':
            model.embed(['test'], **{field: None})
        else:
            tokenizer = Mock()
            tokenizer.apply_chat_template.side_effect = ['full', 'prefix']
            tokenizer.encode.side_effect = [[1], [1, 2]]
            model.compute_ppl([{'role': 'assistant', 'content': 'test'}], tokenizer, **{field: None})
