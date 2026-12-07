"""Model configuration parsing tests."""

import pytest

from llmaccess import ModelConfigError, load_model_config

BASE_ENV = {
    "API_BASE": "http://gw/v1",
    "API_KEY": "sk-main",
}


def test_vllm_provider_uses_hosted_vllm_prefix(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('models:\n  local_vllm:\n    model: m\n    provider: vllm\n    api_base: 127.0.0.1\n')
    config = load_model_config("local_vllm", env={}, config_path=path)
    assert config.provider == "vllm"
    assert config.litellm_model == f"hosted_vllm/{config.model}"


@pytest.mark.parametrize("temperature", [0.0, None])
def test_yaml_temperature_zero_or_unset(tmp_path, temperature):
    path = tmp_path / 'config.yaml'
    value = 'null' if temperature is None else str(temperature)
    path.write_text(f'models:\n  local_vllm:\n    model: m\n    temperature: {value}\n')
    assert load_model_config("local_vllm", env={}, config_path=path).temperature == temperature


# --- .env 里的 LLMACCESS_MODEL_* ---------------------------------------------------


def test_env_spec_with_variable_interpolation():
    env = {
        **BASE_ENV,
        "QWEN_MODEL_3_5": "Qwen3.5-397B-A17B",
        "LLMACCESS_MODEL_translation": (
            "provider=openai,protocol=chat,model=${QWEN_MODEL_3_5},"
            "api_base=${API_BASE},api_key=${API_KEY}"
        ),
    }
    config = load_model_config("translation", env=env)

    assert config.model == "Qwen3.5-397B-A17B"
    assert config.api_base == "http://gw/v1"
    assert config.api_key == "sk-main"
    assert config.protocol == "chat"


def test_env_spec_coerces_types():
    env = {
        "LLMACCESS_MODEL_x": (
            "model=m,temperature=0.7,max_tokens=100,num_retries=5,timeout=60.5"
        )
    }
    config = load_model_config("x", env=env)

    assert config.temperature == 0.7
    assert config.max_tokens == 100
    assert config.num_retries == 5
    assert config.timeout == 60.5


def test_env_spec_selects_model():
    env = {
        **BASE_ENV,
        "QWEN_MODEL_3_5": "builtin-model",
        "LLMACCESS_MODEL_qwen3.5": "model=override-model,api_base=http://other/v1",
    }
    config = load_model_config("qwen3.5", env=env)
    assert config.model == "override-model"


def test_env_spec_unknown_fields_go_to_extra_params():
    env = {"LLMACCESS_MODEL_x": "model=m,custom_flag=abc"}
    config = load_model_config("x", env=env)
    assert config.extra_params["custom_flag"] == "abc"


def test_env_spec_overrides_nested_extra_params(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "models:\n"
        "  qwen:\n"
        "    model: mt-trans\n"
        "    extra_params:\n"
        "      extra_body:\n"
        "        chat_template_kwargs:\n"
        "          enable_thinking: false\n"
        "      reasoning_effort: high\n"
    )
    env = {
        "LLMACCESS_MODEL_qwen": (
            "extra_params.extra_body.chat_template_kwargs.enable_thinking=true"
        )
    }
    config = load_model_config("qwen", env=env, config_path=path)
    assert config.extra_params == {
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": True}
        },
        "reasoning_effort": "high",
    }


def test_env_spec_requires_model():
    with pytest.raises(ModelConfigError) as exc_info:
        load_model_config("x", env={"LLMACCESS_MODEL_x": "provider=openai"})
    assert "model" in str(exc_info.value)


def test_env_spec_rejects_malformed_entry():
    with pytest.raises(ModelConfigError):
        load_model_config("x", env={"LLMACCESS_MODEL_x": "model=m,garbage"})


def test_unknown_protocol_rejected():
    with pytest.raises(ModelConfigError) as exc_info:
        load_model_config("x", env={"LLMACCESS_MODEL_x": "model=m,protocol=telepathy"})
    assert "protocol" in str(exc_info.value)


def test_unresolved_variable_left_intact():
    """引用了不存在的变量时保持原样，便于发现配置问题。"""
    config = load_model_config("x", env={"LLMACCESS_MODEL_x": "model=${NOPE}"})
    assert config.model == "${NOPE}"
