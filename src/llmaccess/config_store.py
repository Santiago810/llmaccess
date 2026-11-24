"""Read configuration resources without changing process environment."""

import os
from importlib.resources import files
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import yaml
from dotenv import dotenv_values, find_dotenv

from .exceptions import ModelConfigError

ConfigPath = Union[str, os.PathLike]


def default_config_text() -> str:
    """Return the bundled configuration template used by ``llmaccess init``.

    This file is only a sample for users to copy into ``~/.llmaccess/config.yaml``;
    it is never loaded as live configuration (see :func:`read_configuration`).
    """
    return files('llmaccess').joinpath('config_template.yaml').read_text(encoding='utf-8')


def _external_environment(env: Optional[Mapping[str, str]]) -> Dict[str, str]:
    if env is not None:
        return dict(env)
    environment = {}
    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        environment.update({
            name: value for name, value in dotenv_values(dotenv_path, interpolate=False).items()
            if value is not None
        })
    environment.update(os.environ)
    return environment


def resolve_config_path(
    config_path: Optional[ConfigPath] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Tuple[Path, bool]:
    """Return the selected path and whether its existence is required."""
    environment = _external_environment(env)
    selected = config_path if config_path is not None else environment.get('LLMACCESS_CONFIG')
    if selected is not None:
        if not str(selected).strip():
            raise ModelConfigError('configuration path must not be empty')
        return Path(selected).expanduser(), True
    directory = Path.home() / '.llmaccess'
    lowercase = directory / 'config.yaml'
    uppercase = directory / 'config.YAML'
    return (uppercase if not lowercase.exists() and uppercase.exists() else lowercase), False


def _parse_yaml(text: str, source: str) -> Dict[str, Any]:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        raise ModelConfigError(f'invalid YAML configuration in {source}') from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ModelConfigError(f'configuration in {source} must be a mapping')
    supported = {'models', 'environment'}
    if set(data) - supported:
        raise ModelConfigError(f'unsupported top-level configuration fields in {source}')
    for section in supported:
        if section in data and not isinstance(data[section], dict):
            raise ModelConfigError(f'configuration section {section!r} must be a mapping')
    for alias, spec in data.get('models', {}).items():
        if not isinstance(alias, str) or not alias or not isinstance(spec, dict):
            raise ModelConfigError('each model alias must be a nonempty string with a mapping')
    for name, value in data.get('environment', {}).items():
        if not isinstance(name, str) or not isinstance(value, (str, int, float, bool)):
            raise ModelConfigError('environment must map variable names to scalar values')
    return data


def read_configuration(
    env: Optional[Mapping[str, str]] = None,
    config_path: Optional[ConfigPath] = None,
) -> Tuple[Dict[str, Any], Dict[str, str], Path]:
    """Read user YAML and overlay isolated environment sources."""
    external_environment = _external_environment(env)
    path, required = resolve_config_path(config_path, external_environment)
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        if required:
            raise ModelConfigError(f'configuration file does not exist: {path}') from None
        data = {}
    except (OSError, UnicodeError):
        raise ModelConfigError(f'cannot read configuration file: {path}') from None
    else:
        data = _parse_yaml(text, str(path))
    data.setdefault('models', {})
    environment: Dict[str, str] = {
        name: str(value).lower() if isinstance(value, bool) else str(value)
        for name, value in data.get('environment', {}).items()
    }
    environment.update(external_environment)
    return data, environment, path
